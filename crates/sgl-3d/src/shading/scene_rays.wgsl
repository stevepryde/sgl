// The scene source's bindings and its readers, for ray queries and pulled
// vertices; its layout is scene_source.wgsl's.
// An instance's entry, at its index, as its object record is
// (scene::rays::instances): what the record lacks for a ray, the inverse of
// its pose, which takes a world ray into its model's space, and its model's
// first mesh record and BVH root (zero when it has no triangles). A hit
// reads its pose, flags and ambient cube from its object record.
struct SceneRayInstance {
 inverse_world:mat4x4<f32>,
 mesh_word:u32,
 bvh_root:u32,
}
@group(1) @binding(1) var<storage,read> scene_source:array<u32>;
@group(1) @binding(2) var<storage,read> scene_instances:array<SceneRayInstance>;

// `tangent` and `bitangent` are its position's derivatives along U and V of
// its first UV set. `uv1`, with `tangent1` and `bitangent1` along it, is its
// second set, decoded only where a map of its material samples it
// (scene_decode_hit), else zero.
struct SceneHit {
 hit:bool, distance:f32, position:vec3<f32>, normal:vec3<f32>,
 geometric_normal:vec3<f32>, front_face:bool, uv:vec2<f32>, color:vec4<f32>,
 instance_id:u32, instance_flags:u32, mesh_id:u32, primitive_id:u32,
 material_word:u32, barycentrics:vec2<f32>,
 tangent:vec3<f32>, bitangent:vec3<f32>, lightmap_uv:vec2<f32>, lightmap_bounds:vec4<f32>, authored_tangent:vec4<f32>,
 uv1:vec2<f32>, tangent1:vec3<f32>, bitangent1:vec3<f32>,
}
// A material's record: its values, textures and binding flags
// (MATERIAL_BINDING_*: lightmap eligibility, derivative frames, casting
// no directional shadow), and the
// word it starts at, where its map bindings' transforms are read
// (scene_map_uv).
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
fn scene_material_values(at:u32)->Material {
 let layers=at+SCENE_MATERIAL_NORMAL_LAYERS;
 let samplers=at+SCENE_MATERIAL_MAP_SAMPLERS;
 return Material(scene_v4(at+SCENE_MATERIAL_BASE),scene_v3(at+SCENE_MATERIAL_EMISSION),scene_f32(at+SCENE_MATERIAL_ENVIRONMENT_SCALE),
 scene_f32(at+SCENE_MATERIAL_METALLIC),scene_f32(at+SCENE_MATERIAL_ROUGHNESS),scene_f32(at+SCENE_MATERIAL_COAT),scene_f32(at+SCENE_MATERIAL_COAT_ROUGHNESS),
 scene_f32(at+SCENE_MATERIAL_NORMAL_SCALE),scene_f32(at+SCENE_MATERIAL_BUMP_SCALE),scene_f32(at+SCENE_MATERIAL_ANISOTROPY_STRENGTH),scene_f32(at+SCENE_MATERIAL_ANISOTROPY_ROTATION),
 scene_f32(at+SCENE_MATERIAL_ALPHA_CUTOFF),scene_source[at+SCENE_MATERIAL_VISIBILITY_GROUP],scene_source[at+SCENE_MATERIAL_FLAGS],
 scene_f32(at+SCENE_MATERIAL_OCCLUSION_STRENGTH),scene_v3(at+SCENE_MATERIAL_SPECULAR_F0),scene_f32(at+SCENE_MATERIAL_SPECULAR),
 array<NormalLayer,2>(scene_normal_layer(layers),scene_normal_layer(layers+SCENE_NORMAL_LAYER_WORDS)),
 scene_source[at+SCENE_MATERIAL_MAPS],scene_f32(at+SCENE_MATERIAL_COAT_NORMAL_SCALE),
 scene_f32(at+SCENE_MATERIAL_IRIDESCENCE),scene_f32(at+SCENE_MATERIAL_IRIDESCENCE_IOR),scene_v2(at+SCENE_MATERIAL_IRIDESCENCE_THICKNESS),
 scene_source[at+SCENE_MATERIAL_MAP_UV_BITS],
 scene_v3(at+SCENE_MATERIAL_ATTENUATION),scene_f32(at+SCENE_MATERIAL_TRANSMISSION),
 scene_f32(at+SCENE_MATERIAL_THICKNESS),scene_f32(at+SCENE_MATERIAL_IOR),scene_f32(at+SCENE_MATERIAL_DISPERSION),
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
// Texel `(x, y)` (already wrapped to `0..size`) of an image's level 0 whose
// texels start at `texels` with width `width` and `is_bc7` format flag.
fn scene_texel_wrapped(texels:u32,width:u32,is_bc7:bool,x:u32,y:u32,srgb:bool)->vec4<f32> {
 var rgba:vec4<f32>;
 if is_bc7 {
  let block=texels+((y>>2u)*(width>>2u)+(x>>2u))*4u;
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
 return scene_texel_wrapped(image_word+SCENE_IMAGE_TEXELS,size.x,scene_source[image_word+SCENE_IMAGE_FORMAT]==SCENE_IMAGE_BC7,x,y,srgb);
}
// An image at `uv` under its map binding's sampler state `state`, at LOD 0,
// explicit since no fragment derivatives exist at a secondary ray hit: a
// sample at level of detail 0 is magnified (Vulkan, Texel Filtering), so it
// takes the state's magnification filter and wrapping. Decode color texels
// before filtering, matching sRGB sampled textures.
fn scene_sample_texture(image_word:u32,uv:vec2<f32>,state:u32,srgb:bool)->vec4<f32> {
 if image_word==0u {
  return vec4(1.);
 }
 let size=scene_image_size(image_word);
 let isize=vec2<i32>(size);
 let texels=image_word+SCENE_IMAGE_TEXELS;
 let is_bc7=scene_source[image_word+SCENE_IMAGE_FORMAT]==SCENE_IMAGE_BC7;
 let wrap_x=sampler_wrap_mode(state,0u);
 let wrap_y=sampler_wrap_mode(state,1u);
 if (state&SAMPLER_MAG_LINEAR)==0u {
  let p=vec2<i32>(floor(uv*vec2<f32>(size)));
  let x=u32(sampler_wrap(p.x,isize.x,wrap_x));
  let y=u32(sampler_wrap(p.y,isize.y,wrap_y));
  return scene_texel_wrapped(texels,size.x,is_bc7,x,y,srgb);
 }
 let footprint=sampler_linear(uv*vec2<f32>(size));
 let i=footprint.texel;
 let f=footprint.weight;
 let x0=u32(sampler_wrap(i.x,isize.x,wrap_x));
 let x1=u32(sampler_wrap(i.x+1,isize.x,wrap_x));
 let y0=u32(sampler_wrap(i.y,isize.y,wrap_y));
 let y1=u32(sampler_wrap(i.y+1,isize.y,wrap_y));
 return mix(
  mix(scene_texel_wrapped(texels,size.x,is_bc7,x0,y0,srgb),scene_texel_wrapped(texels,size.x,is_bc7,x1,y0,srgb),f.x),
  mix(scene_texel_wrapped(texels,size.x,is_bc7,x0,y1,srgb),scene_texel_wrapped(texels,size.x,is_bc7,x1,y1,srgb),f.x),
  f.y);
}
// Image `image_word` at `uv` at a ray hit (scene_sample_texture), as map
// binding `slot` (MATERIAL_SLOT_*) of a record whose map_samplers are
// `samplers` samples it.
fn scene_sample_map(samplers:vec4<u32>,image_word:u32,slot:u32,uv:vec2<f32>,srgb:bool)->vec4<f32> {
 return scene_sample_texture(image_word,uv,material_map_sampler(samplers,slot),srgb);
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
 let mesh=scene_instances[hit.instance_id].mesh_word+hit.mesh_id*SCENE_MESH_WORDS;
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
// (scene_hit_more_maps); scene_map_uv's and scene_sample_map's twin for
// those bindings.
fn scene_sample_more_map(more:SceneMoreMaps,uv:vec2<f32>,material:SceneMaterial,image_word:u32,slot:u32,srgb:bool)->vec4<f32> {
 return scene_sample_texture(image_word,scene_more_map_uv(material,more.word,slot,uv,more.uv1),material_more_map_sampler(more.word,slot),srgb);
}
// A ray hit's base colour, where its first and second UV sets are `uv` and
// `uv1`, with vertex colour `color`: the material's base times the vertex
// colour and its base map at its binding's coordinates at LOD 0.
fn scene_base_color(material:SceneMaterial,uv:vec2<f32>,uv1:vec2<f32>,color:vec4<f32>)->vec4<f32> {
 return material.values.base*color*scene_sample_map(material.values.map_samplers,material.textures[SCENE_TEXTURE_BASE],MATERIAL_SLOT_BASE,scene_map_uv(material,MATERIAL_SLOT_BASE,uv,uv1),true);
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
 return packed_vertex_frame(scene_source[at+PACKED_VERTEX_AXIS],scene_source[at+PACKED_VERTEX_ANGLE_CHART]);
}
fn scene_vertex_uv(at:u32,rect:vec4<f32>)->vec2<f32> {
 return packed_vertex_uv(scene_source[at+PACKED_VERTEX_UV],rect);
}
fn scene_vertex_color(at:u32)->vec4<f32> {
 return packed_vertex_color(scene_source[at+PACKED_VERTEX_COLOR]);
}
fn scene_vertex_lightmap_uv(at:u32)->vec2<f32> {
 return packed_vertex_lightmap_uv(scene_source[at+PACKED_VERTEX_LIGHTMAP_UV]);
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
// Its lightmap chart's bounds, from the chart table of the mesh whose record
// is at `mesh`.
fn scene_vertex_lightmap_bounds(mesh:u32,at:u32)->vec4<f32> {
 let chart=packed_vertex_chart(scene_source[at+PACKED_VERTEX_ANGLE_CHART]);
 return scene_v4(scene_source[mesh+SCENE_MESH_CHARTS]+chart*SCENE_CHART_WORDS);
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
// The vertices of triangle `primitive` of the mesh whose record is at `mesh`.
fn scene_triangle(mesh:u32,primitive:u32)->vec3<u32> {
 let indices=scene_source[mesh+SCENE_MESH_INDICES]+primitive*3u;
 return vec3(scene_source[indices],scene_source[indices+1u],scene_source[indices+2u]);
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
// Vertex `vertex` of the mesh whose record is at `mesh` as instance `index`
// shows it this frame, as the pulled passes read it: deformed when the
// instance deforms (its object record's deformed slot), else its packed
// rest position and frame. Its UV, colour and lightmap UV are its packed
// ones either way, which deformation leaves.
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
// The one hit decode of every trace, portable or hardware: the raw hit's
// instance, mesh and triangle read through its entry, its positions,
// normals and tangents as the instance shows them (scene_shown_position).
fn scene_decode_hit(raw:RawSceneHit,origin:vec3<f32>,direction:vec3<f32>)->SceneHit {
 var result:SceneHit;
 if raw.intersection.x==0u {
  return result;
 }
 let index=raw.intersection.y;
 let instance=scene_instances[index];
 let world=objects[index].model;
 let normal_matrix=transpose(instance.inverse_world);
 let mesh=instance.mesh_word+raw.intersection.z*SCENE_MESH_WORDS;
 let triangle=scene_triangle(mesh,raw.intersection.w);
 let vbase=scene_source[mesh+SCENE_MESH_VERTICES];
 let vertices=vec3(vbase+triangle.x*PACKED_VERTEX_WORDS,vbase+triangle.y*PACKED_VERTEX_WORDS,vbase+triangle.z*PACKED_VERTEX_WORDS);
 let deformed=objects[index].deformed_positions;
 var positions:array<vec3<f32>,3>;
 var frames:array<PackedFrame,3>;
 if deformed!=0u {
  let normals=objects[index].deformed_normals;
  positions=array<vec3<f32>,3>(scene_deformed_position(deformed,mesh,triangle.x),scene_deformed_position(deformed,mesh,triangle.y),scene_deformed_position(deformed,mesh,triangle.z));
  frames=array<PackedFrame,3>(scene_deformed_frame(normals,mesh,triangle.x),scene_deformed_frame(normals,mesh,triangle.y),scene_deformed_frame(normals,mesh,triangle.z));
 } else {
  positions=array<vec3<f32>,3>(scene_vertex_position(vertices.x),scene_vertex_position(vertices.y),scene_vertex_position(vertices.z));
  frames=array<PackedFrame,3>(scene_vertex_frame(vertices.x),scene_vertex_frame(vertices.y),scene_vertex_frame(vertices.z));
 }
 let b=vec3(1.-raw.coords.yz.x-raw.coords.yz.y,raw.coords.yz);
 let rect=scene_mesh_uv_rect(mesh);
 let uv0=scene_vertex_uv(vertices.x,rect);
 let uv1=scene_vertex_uv(vertices.y,rect);
 let uv2=scene_vertex_uv(vertices.z,rect);
 let n=frames[0].normal*b.x+frames[1].normal*b.y+frames[2].normal*b.z;
 result.hit=true;
 result.distance=raw.coords.x;
 // Reconstruct from the ACTUAL offset query origin, never the receiver position.
 result.position=origin+direction*raw.coords.x;
 result.geometric_normal=scene_world_geometric(normal_matrix,positions);
 result.front_face=dot(result.geometric_normal,direction)<0.;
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
 result.lightmap_uv=scene_vertex_lightmap_uv(vertices.x)*b.x+scene_vertex_lightmap_uv(vertices.y)*b.y+scene_vertex_lightmap_uv(vertices.z)*b.z;
 result.lightmap_bounds=scene_vertex_lightmap_bounds(mesh,vertices.x);
 result.instance_id=index;
 result.instance_flags=objects[index].flags;
 result.mesh_id=raw.intersection.z;
 result.primitive_id=raw.intersection.w;
 result.material_word=scene_source[mesh+SCENE_MESH_MATERIAL_WORD];
 result.barycentrics=raw.coords.yz;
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
