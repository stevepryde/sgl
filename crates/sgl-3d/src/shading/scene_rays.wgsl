// The scene source's bindings and its readers, for ray queries and pulled
// vertices; its layout is scene_source.wgsl's.
@group(1) @binding(1) var<storage,read> scene_source:array<u32>;
// Binding 2 holds ray entries and both portable BVH levels. Only the walk
// reads the trees. Entry zero starts at the word named by the first word.
@group(1) @binding(2) var<storage,read> scene_instances:array<u32>;
const SCENE_INSTANCE_WORDS:u32=20u;
const SCENE_INSTANCE_INVERSE:u32=0u;
const SCENE_INSTANCE_MESH:u32=16u;
const SCENE_INSTANCE_BVH_ROOT:u32=17u;
const SCENE_INSTANCE_GEOMETRY_MAP:u32=18u;
const SCENE_INSTANCE_RAY_NORMALS:u32=19u;

fn scene_instance_word(index:u32)->u32 {
 return scene_instances[0]+index*SCENE_INSTANCE_WORDS;
}
fn scene_instance_mesh(index:u32)->u32 {
 return scene_instances[scene_instance_word(index)+SCENE_INSTANCE_MESH];
}
fn scene_instance_column(at:u32)->vec4<f32> {
 return bitcast<vec4<f32>>(vec4(scene_instances[at],scene_instances[at+1u],scene_instances[at+2u],scene_instances[at+3u]));
}
fn scene_instance_inverse(index:u32)->mat4x4<f32> {
 let at=scene_instance_word(index)+SCENE_INSTANCE_INVERSE;
 return mat4x4(scene_instance_column(at),scene_instance_column(at+4u),scene_instance_column(at+8u),scene_instance_column(at+12u));
}

// `tangent` and `bitangent` are its position's derivatives along U and V of
// its first UV set. `uv1`, with `tangent1` and `bitangent1` along it, is its
// second set, decoded only where a map of its material samples it
// (scene_decode_hit), else zero.
struct SceneHit {
 hit:bool, distance:f32, position:vec3<f32>, normal:vec3<f32>,
 geometric_normal:vec3<f32>, front_face:bool, uv:vec2<f32>, color:vec4<f32>,
 instance_id:u32, instance_flags:u32, mesh_id:u32, primitive_id:u32,
 material_word:u32, barycentrics:vec2<f32>,
 tangent:vec3<f32>, bitangent:vec3<f32>, authored_tangent:vec4<f32>,
 uv1:vec2<f32>, tangent1:vec3<f32>, bitangent1:vec3<f32>,
}
// A material's record: its values, textures and binding flags
// (MATERIAL_BINDING_*: vertex frames, casting no directional shadow),
// and the word it starts at, where its map bindings' transforms are
// read (scene_map_uv).
struct SceneMaterial {
 values:Material,
 textures:array<u32,SCENE_TEXTURES>, flags:u32, word:u32,
}
fn scene_f32(at:u32)->f32 {
 return bitcast<f32>(scene_source[at]);
}
fn scene_v2(at:u32)->vec2<f32> {
 return vec2(scene_f32(at),scene_f32(at+1u));
}
fn scene_v3(at:u32)->vec3<f32> {
 return vec3(scene_f32(at),scene_f32(at+1u),scene_f32(at+2u));
}
fn scene_v4(at:u32)->vec4<f32> {
 return vec4(scene_v3(at),scene_f32(at+3u));
}
// The normal layer whose record starts at word `at`.
fn scene_normal_layer(at:u32)->NormalLayer {
 return NormalLayer(scene_v2(at+SCENE_NORMAL_LAYER_CYCLES),scene_f32(at+SCENE_NORMAL_LAYER_SCALE),scene_f32(at+SCENE_NORMAL_LAYER_STRENGTH));
}
fn scene_material_emission(at:u32)->vec3<f32> {
 return scene_v3(at+SCENE_MATERIAL_EMISSION);
}
fn scene_material_flags(at:u32)->u32 {
 return scene_source[at+SCENE_MATERIAL_FLAGS];
}
fn scene_material_values(at:u32)->Material {
 let layers=at+SCENE_MATERIAL_NORMAL_LAYERS;
 let samplers=at+SCENE_MATERIAL_MAP_SAMPLERS;
 return Material(scene_v4(at+SCENE_MATERIAL_BASE),scene_material_emission(at),scene_f32(at+SCENE_MATERIAL_ENVIRONMENT_SCALE),
 scene_f32(at+SCENE_MATERIAL_METALLIC),scene_f32(at+SCENE_MATERIAL_ROUGHNESS),scene_f32(at+SCENE_MATERIAL_COAT),scene_f32(at+SCENE_MATERIAL_COAT_ROUGHNESS),
 scene_f32(at+SCENE_MATERIAL_NORMAL_SCALE),scene_f32(at+SCENE_MATERIAL_BUMP_SCALE),scene_f32(at+SCENE_MATERIAL_ANISOTROPY_STRENGTH),scene_f32(at+SCENE_MATERIAL_ANISOTROPY_ROTATION),
 scene_f32(at+SCENE_MATERIAL_ALPHA_CUTOFF),scene_source[at+SCENE_MATERIAL_VISIBILITY_GROUP],scene_material_flags(at),
 scene_f32(at+SCENE_MATERIAL_OCCLUSION_STRENGTH),scene_v3(at+SCENE_MATERIAL_SPECULAR_F0),scene_f32(at+SCENE_MATERIAL_SPECULAR),
 array<NormalLayer,2>(scene_normal_layer(layers),scene_normal_layer(layers+SCENE_NORMAL_LAYER_WORDS)),
 scene_source[at+SCENE_MATERIAL_MAPS],scene_f32(at+SCENE_MATERIAL_COAT_NORMAL_SCALE),
 scene_f32(at+SCENE_MATERIAL_IRIDESCENCE),scene_f32(at+SCENE_MATERIAL_IRIDESCENCE_IOR),scene_v2(at+SCENE_MATERIAL_IRIDESCENCE_THICKNESS),
 scene_source[at+SCENE_MATERIAL_MAP_UV_BITS],0u, // Toon words load only on visible toon hits.
 scene_v3(at+SCENE_MATERIAL_ATTENUATION),scene_f32(at+SCENE_MATERIAL_TRANSMISSION),
 scene_f32(at+SCENE_MATERIAL_THICKNESS),scene_f32(at+SCENE_MATERIAL_IOR),scene_f32(at+SCENE_MATERIAL_DISPERSION),0u, // Toon words load only on visible toon hits.
 scene_v3(at+SCENE_MATERIAL_SHEEN),scene_f32(at+SCENE_MATERIAL_SHEEN_ROUGHNESS),
 scene_v3(at+SCENE_MATERIAL_DIFFUSE_TRANSMISSION_COLOR),scene_f32(at+SCENE_MATERIAL_DIFFUSE_TRANSMISSION),
 vec4(scene_source[samplers],scene_source[samplers+1u],scene_source[samplers+2u],scene_source[samplers+3u]));
}
// Texture word `texture` (SCENE_TEXTURE_*) of `material`'s record, read
// from the source: the occlusion and specular maps', which a hit reads only
// where their bits are set.
fn scene_material_texture(material:SceneMaterial,texture:u32)->u32 {
 return scene_source[material.word+SCENE_MATERIAL_TEXTURES+texture];
}
fn scene_material(at:u32)->SceneMaterial {
 let first=at+SCENE_MATERIAL_TEXTURES;
 var textures:array<u32,SCENE_TEXTURES>;
 for (var texture=0u;texture<SCENE_TEXTURES;texture++) {
  textures[texture]=scene_source[first+texture];
 }
 return SceneMaterial(scene_material_values(at),textures,scene_source[at+SCENE_MATERIAL_BINDING_FLAGS],at);
}
fn scene_image_size(image_word:u32)->vec2<u32> {
 return vec2(scene_source[image_word+SCENE_IMAGE_WIDTH],scene_source[image_word+SCENE_IMAGE_HEIGHT]);
}
// Specialised only on traces that can see an HDR emission image.
override ray_hdr_enabled:bool=false;
// Texel `(x, y)` (already wrapped to `0..size`) of an image's level whose
// texels start at `texels` with width `width` and format `format`; a
// BC7 level's row holds its edge's block whole.
fn scene_texel_wrapped(texels:u32,width:u32,format:u32,x:u32,y:u32,srgb:bool)->vec4<f32> {
 if ray_hdr_enabled && format==SCENE_IMAGE_HDR {
  let at=texels+2u*(y*width+x);
  return vec4(unpack2x16float(scene_source[at]),unpack2x16float(scene_source[at+1u]));
 }
 var rgba:vec4<f32>;
 if format==SCENE_IMAGE_BC7 {
  let block=texels+((y>>2u)*((width+3u)>>2u)+(x>>2u))*4u;
  let words=vec4(scene_source[block],scene_source[block+1u],scene_source[block+2u],scene_source[block+3u]);
  rgba=bc7_texel(words,((y&3u)<<2u)|(x&3u));
 } else {
  rgba=unpack4x8unorm(scene_source[texels+y*width+x]);
 }
 if srgb {
  return vec4(srgb_to_linear(rgba.rgb),rgba.a);
 }
 return rgba;
}
// Texel `p` of an image's level 0, wrapped by sampler state `state`
// (sampler_state.wgsl), decoded from its block when the image is BC7.
fn scene_texel(image_word:u32,p:vec2<i32>,state:u32,srgb:bool)->vec4<f32> {
 let size=scene_image_size(image_word);
 let x=u32(sampler_wrap(p.x,i32(size.x),sampler_wrap_mode(state,0u)));
 let y=u32(sampler_wrap(p.y,i32(size.y),sampler_wrap_mode(state,1u)));
 return scene_texel_wrapped(image_word+SCENE_IMAGE_TEXELS,size.x,scene_source[image_word+SCENE_IMAGE_FORMAT],x,y,srgb);
}
// Level `level`'s size of an image `size` texels at level 0: each side
// halved, at least one texel (scene::rays, level_size).
fn scene_level_size(size:vec2<u32>,level:u32)->vec2<u32> {
 return max(size>>vec2(level),vec2(1u));
}
// The words level `level` of an image `size` texels at level 0 takes: a
// word per RGBA8 texel, two per HDR texel, four per whole BC7 block.
fn scene_level_words(size:vec2<u32>,format:u32,level:u32)->u32 {
 let at=scene_level_size(size,level);
 if format==SCENE_IMAGE_BC7 {
  return ((at.x+3u)>>2u)*((at.y+3u)>>2u)*4u;
 }
 return select(1u,2u,ray_hdr_enabled && format==SCENE_IMAGE_HDR)*at.x*at.y;
}
// The word where level `level` of the image at `image_word` starts: level
// 0 after its header, a level below it in the chain starting `chain` words
// past the image's first, after the chain's levels above it, at most
// SCENE_IMAGE_MOST_LEVELS.
fn scene_level_texels(image_word:u32,size:vec2<u32>,format:u32,chain:u32,level:u32)->u32 {
 if level==0u {
  return image_word+SCENE_IMAGE_TEXELS;
 }
 var at=image_word+chain;
 for (var above=1u;above<min(level,SCENE_IMAGE_MOST_LEVELS);above++) {
  at+=scene_level_words(size,format,above);
 }
 return at;
}
// One level of an image, `size` texels, whose texels start at `texels`, at
// `uv`, wrapped as sampler state `state` says and filtered bilinearly where
// `linear`, else by its nearest texel. Colour texels are decoded before
// filtering, as an sRGB texture's are.
fn scene_sample_level(texels:u32,size:vec2<u32>,format:u32,uv:vec2<f32>,state:u32,linear:bool,srgb:bool)->vec4<f32> {
 let isize=vec2<i32>(size);
 let wrap_x=sampler_wrap_mode(state,0u);
 let wrap_y=sampler_wrap_mode(state,1u);
 var x0:u32;
 var x1:u32;
 var y0:u32;
 var y1:u32;
 var f=vec2(0.);
 var taps=1u;
 if !linear {
  let p=vec2<i32>(floor(uv*vec2<f32>(size)));
  x0=u32(sampler_wrap(p.x,isize.x,wrap_x));
  y0=u32(sampler_wrap(p.y,isize.y,wrap_y));
  x1=x0;
  y1=y0;
 } else {
  let footprint=sampler_linear(uv*vec2<f32>(size));
  let i=footprint.texel;
  f=footprint.weight;
  x0=u32(sampler_wrap(i.x,isize.x,wrap_x));
  x1=u32(sampler_wrap(i.x+1,isize.x,wrap_x));
  y0=u32(sampler_wrap(i.y,isize.y,wrap_y));
  y1=u32(sampler_wrap(i.y+1,isize.y,wrap_y));
  taps=4u;
 }
 var samples=array<vec4<f32>,4>(vec4(0.),vec4(0.),vec4(0.),vec4(0.));
 for (var tap=0u;tap<taps;tap++) {
  let x=select(x0,x1,(tap&1u)!=0u);
  let y=select(y0,y1,(tap&2u)!=0u);
  samples[tap]=scene_texel_wrapped(texels,size.x,format,x,y,srgb);
 }
 if !linear {
  return samples[0];
 }
 return mix(mix(samples[0],samples[1],f.x),mix(samples[2],samples[3],f.x),f.y);
}
// An image at `uv` under its map binding's sampler state `state`, where a
// ray's cone covers `footprint` of its UV square (surface_ray.wgsl,
// ray_map_footprint), its level of detail explicit, since no fragment
// derivatives exist at a ray hit: half the log2 of the texels the footprint
// covers, the level whose texel spans the footprint's side, as ray cones
// give a hit its level of detail from the texel and world areas of its
// triangle and the cone's width and angle at it (Akenine-Möller et al.,
// "Texture Level of Detail Strategies for Real-Time Ray Tracing", Ray
// Tracing Gems ch. 20, 2019), here with the cone's cross-section over the
// surface's area per unit of the map's coordinates. A level of detail at or
// below 0, a footprint of 0 among them, is magnified: level 0 by the state's
// magnification filter (Vulkan 1.3, Texel Filtering). Above 0 it is
// minified by the state's minification filter and mipmap filter, by the
// same rule: none takes level 0, nearest the level ceil(lod + 0.5) - 1,
// linear the blend of the two levels around it, the level of detail clamped
// to the chain the sample's use has (`SCENE_IMAGE_COLOR_CHAIN` for colour,
// else `SCENE_IMAGE_DATA_CHAIN`); an image without one has level 0 alone.
fn scene_sample_texture(image_word:u32,uv:vec2<f32>,state:u32,srgb:bool,footprint:f32)->vec4<f32> {
 if image_word==0u {
  return vec4(1.);
 }
 let size=scene_image_size(image_word);
 var lod=0.;
 if footprint>0. {
  // HDR fields can be a single row. The longer side of the equivalent
  // square UV footprint sets its mip, as the maximum texel derivative
  // does in isotropic filtering. Keep authored maps on their area rule.
  var texels=f32(size.x)*f32(size.y);
  if ray_hdr_enabled && scene_source[image_word+SCENE_IMAGE_FORMAT]==SCENE_IMAGE_HDR {
   let side=f32(max(size.x,size.y));
   texels=side*side;
  }
  lod=.5*log2(footprint*texels);
 }
 return scene_sample_image(image_word,uv,state,srgb,size,lod);
}
fn scene_sample_software(image_word:u32,uv:vec2<f32>,state:u32,srgb:bool,size:vec2<u32>,lod:f32)->vec4<f32> {
 let format=scene_source[image_word+SCENE_IMAGE_FORMAT];
 let first=image_word+SCENE_IMAGE_TEXELS;
 var linear=(state&SAMPLER_MAG_LINEAR)!=0u;
 var upper_texels=first;
 var upper_size=size;
 var lower_texels=first;
 var lower_size=size;
 var blend=0.;
 var steps=1u;
 if lod>0. {
  linear=(state&SAMPLER_MIN_LINEAR)!=0u;
  var chain=scene_source[image_word+SCENE_IMAGE_DATA_CHAIN];
  if srgb {
   chain=scene_source[image_word+SCENE_IMAGE_COLOR_CHAIN];
  }
  var mip=sampler_mip_filter(state);
  if ray_hdr_enabled && format==SCENE_IMAGE_HDR {
   mip=SAMPLER_MIP_LINEAR;
  }
  var last=0u;
  if chain!=0u && mip!=SAMPLER_MIP_NONE {
   last=min(scene_source[image_word+SCENE_IMAGE_LEVELS],SCENE_IMAGE_MOST_LEVELS)-1u;
  }
  if last>0u {
   let clamped=min(lod,f32(last));
   if mip==SAMPLER_MIP_NEAREST {
    let level=min(u32(max(ceil(clamped+.5)-1.,0.)),last);
    upper_texels=scene_level_texels(image_word,size,format,chain,level);
    upper_size=scene_level_size(size,level);
   } else {
    let upper=min(u32(floor(clamped)),last);
    let lower=min(upper+1u,last);
    upper_texels=scene_level_texels(image_word,size,format,chain,upper);
    upper_size=scene_level_size(size,upper);
    if lower!=upper {
     // The level below follows it in the chain; level 1 starts the chain.
     lower_texels=upper_texels+scene_level_words(size,format,upper);
     if upper==0u {
      lower_texels=image_word+chain;
     }
     lower_size=scene_level_size(size,lower);
     blend=clamped-f32(upper);
     steps=2u;
    }
   }
  }
 }
 var above=vec4(0.);
 var below=vec4(0.);
 for (var step=0u;step<steps;step++) {
  let texels=select(upper_texels,lower_texels,step!=0u);
  let at=select(upper_size,lower_size,step!=0u);
  let sample=scene_sample_level(texels,at,format,uv,state,linear || (ray_hdr_enabled && format==SCENE_IMAGE_HDR),srgb);
  if step==0u {
   above=sample;
  } else {
   below=sample;
  }
 }
 if steps==1u {
  return above;
 }
 return mix(above,below,blend);
}
// Image `image_word` at `uv` at a ray hit whose cone covers `footprint` of
// its UV square (scene_sample_texture), as map binding `slot`
// (MATERIAL_SLOT_*) of a record whose map_samplers are `samplers` samples
// it.
fn scene_sample_map(samplers:vec4<u32>,image_word:u32,slot:u32,uv:vec2<f32>,srgb:bool,footprint:f32)->vec4<f32> {
 return scene_sample_texture(image_word,uv,material_map_sampler(samplers,slot),srgb,footprint);
}
// Map binding `slot`'s transform of the material whose record is at word
// `at`.
fn scene_map_uv_rows(at:u32,slot:u32)->MapUv {
 let rows=at+SCENE_MATERIAL_MAP_UVS+slot*SCENE_MAP_UV_WORDS;
 return MapUv(scene_v3(rows+SCENE_MAP_UV_U),scene_v3(rows+SCENE_MAP_UV_V));
}
// Whether map binding `slot` of a record whose map_uv_bits are `bits`
// samples the second UV set, and whether through a transform.
fn scene_map_on_uv1(bits:u32,slot:u32)->bool {
 return (bits&(1u<<slot))!=0u;
}
fn scene_map_transformed(bits:u32,slot:u32)->bool {
 return (bits&(1u<<(slot+MAP_UV_TRANSFORMED_SHIFT)))!=0u;
}
// Where map binding `slot` (MATERIAL_SLOT_*) of `material` samples at a
// point whose first and second UV sets are `uv` and `uv1`: its set, through
// its transform, read from the record only where its bit is set. Ray hits'
// one resolution, as material_map_uv is raster's
// (specs/sgl3d-architecture.md, Material map coordinates).
fn scene_map_uv(material:SceneMaterial,slot:u32,uv:vec2<f32>,uv1:vec2<f32>)->vec2<f32> {
 let bits=material.values.map_uv_bits;
 var coordinates=uv;
 if scene_map_on_uv1(bits,slot) {
  coordinates=uv1;
 }
 if scene_map_transformed(bits,slot) {
  coordinates=map_uv_transform(scene_map_uv_rows(material.word,slot),coordinates);
 }
 return coordinates;
}
// The second UV set at `hit`, from its triangle: what scene_decode_hit
// leaves zero where none of the record's first sixteen map bindings samples
// it, for a map binding past them that does.
fn scene_hit_uv1(hit:SceneHit)->vec2<f32> {
 let mesh=scene_instance_mesh(hit.instance_id)+hit.mesh_id*SCENE_MESH_WORDS;
 let triangle=scene_triangle(mesh,hit.primitive_id);
 let b=vec3(1.-hit.barycentrics.x-hit.barycentrics.y,hit.barycentrics);
 return scene_vertex_uv1(mesh,triangle.x)*b.x+scene_vertex_uv1(mesh,triangle.y)*b.y+scene_vertex_uv1(mesh,triangle.z)*b.z;
}
// Where map binding `slot` of `material`, one past the record's sixteen
// (MATERIAL_FIRST_MORE_SLOT on), samples at a point whose first and second
// UV sets are `uv` and `uv1`, as the record's word for those bindings
// `word` (material_more_map_*) says: scene_map_uv's twin for them.
fn scene_more_map_uv(material:SceneMaterial,word:u32,slot:u32,uv:vec2<f32>,uv1:vec2<f32>)->vec2<f32> {
 var coordinates=uv;
 if material_more_map_on_uv1(word,slot) {
  coordinates=uv1;
 }
 if material_more_map_transformed(word,slot) {
  coordinates=map_uv_transform(scene_map_uv_rows(material.word,slot),coordinates);
 }
 return coordinates;
}
// The record's word of `material`'s map bindings past its sixteen, which
// only their samples read.
fn scene_material_more_maps(material:SceneMaterial)->u32 {
 return scene_source[material.word+SCENE_MATERIAL_MORE_MAPS];
}
// What the map bindings past the record's sixteen read at a hit, once for
// all of them: the record's word for them, and the hit's second UV set where
// one of them samples it, scene_decode_hit's where one of the first sixteen
// does too, else from the triangle (scene_hit_uv1).
struct SceneMoreMaps {
 word:u32,
 uv1:vec2<f32>,
}
fn scene_hit_more_maps(hit:SceneHit,material:SceneMaterial)->SceneMoreMaps {
 let word=scene_material_more_maps(material);
 var uv1=hit.uv1;
 let first_sixteen=(material.values.map_uv_bits&((1u<<MAP_UV_TRANSFORMED_SHIFT)-1u))!=0u;
 if (word&((1u<<MATERIAL_MORE_MAPS_TRANSFORMED_SHIFT)-1u))!=0u && !first_sixteen {
  uv1=scene_hit_uv1(hit);
 }
 return SceneMoreMaps(word,uv1);
}
// Image `image_word` at a hit whose first UV set is `uv` as map binding
// `slot` of `material`, one past the record's sixteen, samples it: at its
// set and transform (scene_more_map_uv) in its sampler state, from `more`
// (scene_hit_more_maps), where the ray's cone covers `footprint` of its UV
// square; scene_map_uv's and scene_sample_map's twin for those bindings.
fn scene_sample_more_map(more:SceneMoreMaps,uv:vec2<f32>,material:SceneMaterial,image_word:u32,slot:u32,srgb:bool,footprint:f32)->vec4<f32> {
 return scene_sample_texture(image_word,scene_more_map_uv(material,more.word,slot,uv,more.uv1),material_more_map_sampler(more.word,slot),srgb,footprint);
}
// A ray hit's base colour, where its first and second UV sets are `uv` and
// `uv1`, with vertex colour `color`: the material's base times the vertex
// colour and its base map at its binding's coordinates, where the ray's
// cone covers `footprint` of the map's UV square (0: level 0).
fn scene_base_color(material:SceneMaterial,uv:vec2<f32>,uv1:vec2<f32>,color:vec4<f32>,footprint:f32)->vec4<f32> {
 return material.values.base*color*scene_sample_map(material.values.map_samplers,material.textures[SCENE_TEXTURE_BASE],MATERIAL_SLOT_BASE,scene_map_uv(material,MATERIAL_SLOT_BASE,uv,uv1),true,footprint);
}
// The rectangle the packed UVs of the mesh whose record is at `mesh` span
// (min in xy, extent in zw).
fn scene_mesh_uv_rect(mesh:u32)->vec4<f32> {
 return scene_v4(mesh+SCENE_MESH_UV_RECT);
}
// The packed vertex (packed_vertex.wgsl) whose record starts at word `at`,
// field by field; its UV across its mesh's rectangle `rect`.
fn scene_vertex_position(at:u32)->vec3<f32> {
 return scene_v3(at+PACKED_VERTEX_POSITION);
}
fn scene_vertex_frame(at:u32)->PackedFrame {
 return packed_vertex_frame(scene_source[at+PACKED_VERTEX_FRAME],scene_source[at+PACKED_VERTEX_FRAME_HANDED]);
}
fn scene_vertex_uv(at:u32,rect:vec4<f32>)->vec2<f32> {
 return packed_vertex_uv(scene_source[at+PACKED_VERTEX_UV],rect);
}
fn scene_vertex_color(at:u32)->vec4<f32> {
 return packed_vertex_color(scene_source[at+PACKED_VERTEX_COLOR]);
}
// Vertex `vertex`'s second UV set of the mesh whose record is at `mesh`:
// zero for a mesh without one.
fn scene_vertex_uv1(mesh:u32,vertex:u32)->vec2<f32> {
 let at=scene_source[mesh+SCENE_MESH_UV1];
 if at==0u {
  return vec2(0.);
 }
 return packed_vertex_uv(scene_source[at+SCENE_UV1_VERTICES+vertex],scene_v4(at+SCENE_UV1_RECT));
}
// Vertex `vertex`'s shader data of the mesh whose record is at `mesh`: zero
// for a mesh without any.
fn scene_vertex_shader_data(mesh:u32,vertex:u32)->vec4<f32> {
 let data=scene_source[mesh+SCENE_MESH_SHADER_DATA];
 if data==0u {
  return vec4(0.);
 }
 return scene_v4(data+vertex*SCENE_SHADER_DATA_WORDS);
}
// The record words of vertex `vertex` of the mesh whose record is at `mesh`.
fn scene_vertex_word(mesh:u32,vertex:u32)->u32 {
 return scene_source[mesh+SCENE_MESH_VERTICES]+vertex*PACKED_VERTEX_WORDS;
}
fn scene_triangle_at(indices:u32)->vec3<u32> {
 return vec3(scene_source[indices],scene_source[indices+1u],scene_source[indices+2u]);
}
// The vertices of triangle `primitive` of the mesh whose record is at `mesh`.
fn scene_triangle(mesh:u32,primitive:u32)->vec3<u32> {
 return scene_triangle_at(scene_source[mesh+SCENE_MESH_INDICES]+primitive*3u);
}
fn scene_vertex_words(mesh:u32,primitive:u32)->vec3<u32> {
 let triangle=scene_triangle(mesh,primitive);
 return vec3(scene_vertex_word(mesh,triangle.x),scene_vertex_word(mesh,triangle.y),scene_vertex_word(mesh,triangle.z));
}
// Vertex `vertex` of the mesh whose record is at `mesh` as a deforming
// instance deforms it (deformation.wgsl): its position in the slot that
// starts at word `slot`, one of its object record's position slots, and
// its normal and tangent among the normals that start at word `normals`.
fn scene_deformed_vertex(mesh:u32,vertex:u32)->u32 {
 return scene_source[mesh+SCENE_MESH_FIRST_VERTEX]+vertex;
}
fn scene_deformed_position(slot:u32,mesh:u32,vertex:u32)->vec3<f32> {
 return scene_v3(slot+scene_deformed_vertex(mesh,vertex)*DEFORMED_POSITION_WORDS);
}
fn scene_deformed_frame(normals:u32,mesh:u32,vertex:u32)->PackedFrame {
 let at=normals+scene_deformed_vertex(mesh,vertex)*DEFORMED_NORMAL_WORDS;
 return PackedFrame(scene_v3(at),scene_v4(at+DEFORMED_TANGENT));
}
fn scene_ray_v3(at:u32)->vec3<f32> {
 return vec3(bitcast<f32>(scene_instances[at]),bitcast<f32>(scene_instances[at+1u]),bitcast<f32>(scene_instances[at+2u]));
}
fn scene_ray_v4(at:u32)->vec4<f32> {
 return vec4(bitcast<f32>(scene_instances[at]),bitcast<f32>(scene_instances[at+1u]),bitcast<f32>(scene_instances[at+2u]),bitcast<f32>(scene_instances[at+3u]));
}
fn scene_ray_deformed_position(slot:u32,mesh:u32,vertex:u32)->vec3<f32> {
 return scene_ray_v3(slot+scene_deformed_vertex(mesh,vertex)*DEFORMED_POSITION_WORDS);
}
fn scene_ray_deformed_frame(normals:u32,mesh:u32,vertex:u32)->PackedFrame {
 let at=normals+scene_deformed_vertex(mesh,vertex)*DEFORMED_NORMAL_WORDS;
 return PackedFrame(scene_ray_v3(at),scene_ray_v4(at+DEFORMED_TANGENT));
}
// Vertex `vertex` of the mesh whose record is at `mesh` as hardware rays trace
// instance `index`: its retained ray-snapshot position when present, else its
// current deformed slot, else its packed rest position.
fn scene_traced_position(index:u32,mesh:u32,vertex:u32)->vec3<f32> {
 let deformed=objects[index].deformed_positions;
 if deformed!=0u {
  let snap=scene_instances[scene_instance_word(index)+SCENE_INSTANCE_BVH_ROOT];
  if snap!=0u {
   return scene_ray_deformed_position(snap,mesh,vertex);
  }
  return scene_deformed_position(deformed,mesh,vertex);
 }
 return scene_vertex_position(scene_vertex_word(mesh,vertex));
}
// Vertex `vertex` of the mesh whose record is at `mesh` as instance `index`
// shows it this frame, as the pulled passes read it: deformed when the
// instance deforms (its object record's deformed slot), else its packed
// rest position and frame. Deformation leaves its UVs and colour unchanged.
fn scene_shown_position(index:u32,mesh:u32,vertex:u32)->vec3<f32> {
 let deformed=objects[index].deformed_positions;
 if deformed!=0u {
  return scene_deformed_position(deformed,mesh,vertex);
 }
 return scene_vertex_position(scene_vertex_word(mesh,vertex));
}
fn scene_shown_frame(index:u32,mesh:u32,vertex:u32)->PackedFrame {
 if objects[index].deformed_positions!=0u {
  return scene_deformed_frame(objects[index].deformed_normals,mesh,vertex);
 }
 return scene_vertex_frame(scene_vertex_word(mesh,vertex));
}
// The texture coordinates of triangle `vertices` of a mesh whose UVs span
// `rect`, and its colour, at barycentrics `b`, as a hit's shading and the
// masked any-hit test read them.
fn scene_interpolated_uv(rect:vec4<f32>,vertices:vec3<u32>,b:vec3<f32>)->vec2<f32> {
 return scene_vertex_uv(vertices.x,rect)*b.x+scene_vertex_uv(vertices.y,rect)*b.y+scene_vertex_uv(vertices.z,rect)*b.z;
}
// The second UV set of triangle `triangle`, its vertices' indices, of the
// mesh whose record is at `mesh`, at barycentrics `b`.
fn scene_interpolated_uv1(mesh:u32,triangle:vec3<u32>,b:vec3<f32>)->vec2<f32> {
 return scene_vertex_uv1(mesh,triangle.x)*b.x+scene_vertex_uv1(mesh,triangle.y)*b.y+scene_vertex_uv1(mesh,triangle.z)*b.z;
}
// A triangle's position derivatives along a UV set, from its edges `dp1`
// and `dp2` and the set's along them, `duv1` and `duv2`; zero where the
// set does not span the triangle.
fn scene_uv_frame(dp1:vec3<f32>,dp2:vec3<f32>,duv1:vec2<f32>,duv2:vec2<f32>)->MapUvFrame {
 let determinant=duv1.x*duv2.y-duv1.y*duv2.x;
 if abs(determinant)>1e-12 {
  return MapUvFrame((dp1*duv2.y-dp2*duv1.y)/determinant,(dp2*duv1.x-dp1*duv2.x)/determinant);
 }
 return MapUvFrame(vec3(0.),vec3(0.));
}
fn scene_interpolated_color(vertices:vec3<u32>,b:vec3<f32>)->vec4<f32> {
 return scene_vertex_color(vertices.x)*b.x+scene_vertex_color(vertices.y)*b.y+scene_vertex_color(vertices.z)*b.z;
}
fn scene_world_geometric(normal_matrix:mat4x4<f32>,positions:array<vec3<f32>,3>)->vec3<f32> {
 let e1=positions[1]-positions[0];
 let e2=positions[2]-positions[0];
 // Preserve the authored front side under mirrored instances, as raster does.
 return normalize((normal_matrix*vec4(cross(e1,e2),0.)).xyz);
}
// Lifts a surface point `position` along unit `normal` by a scale-adaptive
// offset so rays clear f32 rounding on the receiver's plane. Ports NVIDIA
// Falcor 759aad0's computeRayOrigin (Source/Falcor/Utils/Geometry/
// GeometryHelpers.slang; BSD-3-Clause, src/LICENSE-falcor.txt), Wächter and
// Binder (Ray Tracing Gems, ch. 6).
fn scene_offset_ray_origin(position:vec3<f32>,normal:vec3<f32>,f_scale:f32,i_scale:f32)->vec3<f32> {
 let origin=1./16.;
 // Per-component integer offset to the bit representation of the position.
 let i_off=vec3<i32>(normal*i_scale);
 let i_pos=bitcast<vec3<f32>>(bitcast<vec3<i32>>(position)+select(i_off,-i_off,position<vec3(0.)));
 // A small fixed offset near the origin, the scaled one elsewhere.
 let f_off=normal*f_scale;
 return select(i_pos,position+f_off,abs(position)<vec3(origin));
}
struct SceneReceiverPlane {
 normal:vec3<f32>,
 point:vec3<f32>,
}
// A raster ID holds the instance plus one and the triangle's first index
// word, not a mesh ID. In prepare_model the first section table immediately
// follows the mesh records, and index ranges increase in mesh order.
// Binary search halves even a full u32 address space in 32 steps (AR-12).
const SCENE_RECEIVER_SEARCH_STEPS:u32=32u;
fn scene_receiver_plane(receiver:vec2<u32>)->SceneReceiverPlane {
 if receiver.x==0u { return SceneReceiverPlane(vec3(0.),vec3(0.)); }
 let index=receiver.x-1u;
 let first=scene_instance_mesh(index);
 var lo=0u;
 var hi=(scene_source[first+SCENE_MESH_SECTIONS]-first)/SCENE_MESH_WORDS;
 for(var step=0u;step<SCENE_RECEIVER_SEARCH_STEPS;step++) {
  if hi-lo<=1u { break; }
  let mid=(lo+hi)/2u;
  if scene_source[first+mid*SCENE_MESH_WORDS+SCENE_MESH_INDICES]<=receiver.y {
   lo=mid;
  } else {
   hi=mid;
  }
 }
 if hi-lo!=1u { return SceneReceiverPlane(vec3(0.),vec3(0.)); }
 // The receiver uses the current pose, even if a hit would use a
 // retained deformation snapshot or the portable BVH omits it.
 let mesh=first+lo*SCENE_MESH_WORDS;
 let t=scene_triangle_at(receiver.y);
 let positions=array(scene_shown_position(index,mesh,t.x),
                     scene_shown_position(index,mesh,t.y),
                     scene_shown_position(index,mesh,t.z));
 let e1=positions[1]-positions[0];
 let e2=positions[2]-positions[0];
 let raw=(transpose(scene_instance_inverse(index))*vec4(cross(e1,e2),0.)).xyz;
 let len_sq=dot(raw,raw);
 if !(len_sq>0.) { return SceneReceiverPlane(vec3(0.),vec3(0.)); }
 let point=(objects[index].model*vec4(positions[0],1.)).xyz;
 return SceneReceiverPlane(raw*inverseSqrt(len_sq),point);
}
struct SceneRay {
 origin:vec4<f32>,
 direction:vec4<f32>,
}
// A traversal's hit: whether it hit, the instance's index, the mesh and the
// triangle; its distance and barycentrics.
struct RawSceneHit {
 intersection:vec4<u32>,
 coords:vec4<f32>,
}
// A triangle's vertices, whose tangents a hit interpolates.
const SCENE_TRIANGLE_VERTICES:u32=3u;
// Geometry of an accepted hit, portable or hardware. Keep the addresses and
// positions used for facing so shading can continue without fetching them again.
struct SceneHitGeometry {
 id:vec3<u32>, // instance, mesh, primitive
 distance:f32, material_word:u32, front_face:bool, geometric_normal:vec3<f32>,
 mesh:u32, triangle:vec3<u32>, vertices:vec3<u32>,
 positions:array<vec3<f32>,3>, normal_matrix:mat4x4<f32>,
}
fn scene_hit_geometry(raw:RawSceneHit,direction:vec3<f32>)->SceneHitGeometry {
 let id=raw.intersection.yzw;
 let index=id.x;
 let normal_matrix=transpose(scene_instance_inverse(index));
 let mesh=scene_instance_mesh(index)+id.y*SCENE_MESH_WORDS;
 let triangle=scene_triangle(mesh,id.z);
 let vbase=scene_source[mesh+SCENE_MESH_VERTICES];
 let vertices=vec3(vbase+triangle.x*PACKED_VERTEX_WORDS,vbase+triangle.y*PACKED_VERTEX_WORDS,vbase+triangle.z*PACKED_VERTEX_WORDS);
 let deformed=objects[index].deformed_positions;
 var positions:array<vec3<f32>,3>;
 if deformed!=0u {
  let snap=scene_instances[scene_instance_word(index)+SCENE_INSTANCE_BVH_ROOT];
  if snap!=0u {
   positions=array<vec3<f32>,3>(scene_ray_deformed_position(snap,mesh,triangle.x),scene_ray_deformed_position(snap,mesh,triangle.y),scene_ray_deformed_position(snap,mesh,triangle.z));
  } else {
   positions=array<vec3<f32>,3>(scene_deformed_position(deformed,mesh,triangle.x),scene_deformed_position(deformed,mesh,triangle.y),scene_deformed_position(deformed,mesh,triangle.z));
  }
 } else {
  positions=array<vec3<f32>,3>(scene_vertex_position(vertices.x),scene_vertex_position(vertices.y),scene_vertex_position(vertices.z));
 }
 let geometric=scene_world_geometric(normal_matrix,positions);
 return SceneHitGeometry(id,raw.coords.x,scene_source[mesh+SCENE_MESH_MATERIAL_WORD],dot(geometric,direction)<0.,geometric,
  mesh,triangle,vertices,positions,normal_matrix);
}
fn scene_decode_hit(raw:RawSceneHit,origin:vec3<f32>,direction:vec3<f32>)->SceneHit {
 if raw.intersection.x==0u {
  return SceneHit();
 }
 return scene_complete_hit(scene_hit_geometry(raw,direction),raw.coords.yz,origin,direction);
}
fn scene_complete_hit(hit:SceneHitGeometry,barycentrics:vec2<f32>,origin:vec3<f32>,direction:vec3<f32>)->SceneHit {
 let index=hit.id.x;
 let world=objects[index].model;
 let normal_matrix=hit.normal_matrix;
 let mesh=hit.mesh;
 let triangle=hit.triangle;
 let vertices=hit.vertices;
 let positions=hit.positions;
 var frames:array<PackedFrame,3>;
 if objects[index].deformed_positions!=0u {
  let snap=scene_instances[scene_instance_word(index)+SCENE_INSTANCE_RAY_NORMALS];
  if snap!=0u {
   frames=array<PackedFrame,3>(scene_ray_deformed_frame(snap,mesh,triangle.x),scene_ray_deformed_frame(snap,mesh,triangle.y),scene_ray_deformed_frame(snap,mesh,triangle.z));
  } else {
   let normals=objects[index].deformed_normals;
   frames=array<PackedFrame,3>(scene_deformed_frame(normals,mesh,triangle.x),scene_deformed_frame(normals,mesh,triangle.y),scene_deformed_frame(normals,mesh,triangle.z));
  }
 } else {
  frames=array<PackedFrame,3>(scene_vertex_frame(vertices.x),scene_vertex_frame(vertices.y),scene_vertex_frame(vertices.z));
 }
 let b=vec3(1.-barycentrics.x-barycentrics.y,barycentrics);
 let rect=scene_mesh_uv_rect(mesh);
 let uv0=scene_vertex_uv(vertices.x,rect);
 let uv1=scene_vertex_uv(vertices.y,rect);
 let uv2=scene_vertex_uv(vertices.z,rect);
 let n=frames[0].normal*b.x+frames[1].normal*b.y+frames[2].normal*b.z;
 var result:SceneHit;
 result.hit=true;
 result.distance=hit.distance;
 // Reconstruct from the ACTUAL offset query origin, never the receiver position.
 result.position=origin+direction*hit.distance;
 result.geometric_normal=hit.geometric_normal;
 result.front_face=hit.front_face;
 result.normal=normalize((normal_matrix*vec4(n,0.)).xyz);
 // Match raster: transform and orthogonalize each authored vertex frame before
 // interpolation, then reorthogonalize the interpolated tangent at shading.
 var tangent=vec4(0.);
 for(var k=0u;k<SCENE_TRIANGLE_VERTICES;k++) {
  let authored=frames[k].tangent;
  let vertex_n=normalize((normal_matrix*vec4(frames[k].normal,0.)).xyz);
  let transformed=(world*vec4(authored.xyz,0.)).xyz;
  let projected=transformed-vertex_n*dot(vertex_n,transformed);
  let direction=select(vec3(0.),normalize(projected),dot(projected,projected)>0.);
  tangent+=vec4(direction,authored.w)*b[k];
 }
 tangent.w*=select(1.,-1.,dot(world[0].xyz,cross(world[1].xyz,world[2].xyz))<0.);
 result.authored_tangent=tangent;
 if !result.front_face {
  result.normal=-result.normal;
 }
 result.uv=uv0*b.x+uv1*b.y+uv2*b.z;
 result.color=scene_interpolated_color(vertices,b);
 result.instance_id=index;
 result.instance_flags=objects[index].flags;
 result.mesh_id=hit.id.y;
 result.primitive_id=hit.id.z;
 result.material_word=hit.material_word;
 result.barycentrics=barycentrics;
 let dp1=(world*vec4(positions[1]-positions[0],0.)).xyz;
 let dp2=(world*vec4(positions[2]-positions[0],0.)).xyz;
 let first=scene_uv_frame(dp1,dp2,uv1-uv0,uv2-uv0);
 result.tangent=first.du;
 result.bitangent=first.dv;
 // Its second UV set, where a map binding of its material samples it.
 if (scene_source[result.material_word+SCENE_MATERIAL_MAP_UV_BITS]&((1u<<MAP_UV_TRANSFORMED_SHIFT)-1u))!=0u {
  let a=scene_vertex_uv1(mesh,triangle.x);
  let c=scene_vertex_uv1(mesh,triangle.y);
  let d=scene_vertex_uv1(mesh,triangle.z);
  result.uv1=a*b.x+c*b.y+d*b.z;
  let second=scene_uv_frame(dp1,dp2,c-a,d-a);
  result.tangent1=second.du;
  result.bitangent1=second.dv;
 }
 return result;
}

fn scene_texture_size(image_word:u32)->vec2<u32> {
 if image_word==0u {
  return vec2(1u);
 }
 return scene_image_size(image_word);
}

// HDR images supply absolute radiance, ordinary images modulate the factor.
fn ray_mapped_emission(material:SceneMaterial,texel:vec3<f32>)->vec3<f32> {
 let image=material.textures[SCENE_TEXTURE_EMISSION];
 if ray_hdr_enabled && image!=0u && scene_source[image+SCENE_IMAGE_FORMAT]==SCENE_IMAGE_HDR {
  return texel;
 }
 return material.values.emission*texel;
}

// A light may represent the emission of one fixture while another
// instance of that same model supplies its own. Both still block rays.
fn ray_emits_into_gi(material_flags:u32,instance_flags:u32)->bool {
 return (material_flags&MATERIAL_EMITS_INTO_GI)!=0u && (instance_flags&OBJECT_NO_GI_EMISSION)==0u;
}
