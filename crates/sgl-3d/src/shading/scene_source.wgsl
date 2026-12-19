// The scene source's layout: a header, then the ranges content owns
// (scene::rays): each image's levels, each material's record, each model's
// consecutive mesh records, each mesh's section table, packed vertices
// (packed_vertex.wgsl) and indices, a deforming model's influences and morph
// targets, a deforming instance's joint matrices, morph weights and
// deformed vertices (deformation.wgsl). The BVH roots alone address
// scene_instances, where both levels of the portable hierarchy live.
// Word 0 starts no record, so a zero image or BVH root word means none.
// The header's words: the enabled material visibility groups and the
// instance BVHs' roots.
const SCENE_HEADER_VISIBILITY_MASK:u32=0u;
const SCENE_HEADER_STATIC_ROOT:u32=1u;
const SCENE_HEADER_MOVING_ROOT:u32=2u;
// An image's: its size and format; the levels each of its chains holds,
// level 0 among them (1: level 0 alone); the words past its first where
// its colour chain's (sRGB, averaged in linear light) and its data chain's
// (averaged as stored) level 1 start, 0 for a use it has no chain for;
// then level 0 row by row. RGBA8 uses one word per texel, linear HDR
// two half pairs per texel and BC7 four words per 4×4 block. A chain's levels follow one another the same way, each
// half the one above's size, at least 1 texel a side.
const SCENE_IMAGE_WIDTH:u32=0u;
const SCENE_IMAGE_HEIGHT:u32=1u;
const SCENE_IMAGE_FORMAT:u32=2u;
const SCENE_IMAGE_LEVELS:u32=3u;
const SCENE_IMAGE_COLOR_CHAIN:u32=4u;
const SCENE_IMAGE_DATA_CHAIN:u32=5u;
const SCENE_IMAGE_TEXELS:u32=6u;
// An image's formats.
const SCENE_IMAGE_RGBA8:u32=0u;
const SCENE_IMAGE_BC7:u32=1u;
const SCENE_IMAGE_HDR:u32=2u;
// The most levels an image's chain holds: a 16384-texel side's
// (`content::load_budget::MAX_IMAGE_SIDE`).
const SCENE_IMAGE_MOST_LEVELS:u32=15u;
// A mesh record's: its packed vertices', indices' and material record's
// words; its first vertex among its model's, where a deforming instance's
// vertices of it start (deformation.wgsl); the rectangle its packed
// UVs span (min in xy, extent in zw); its section table's first word
// and section count; the first words of its shader data
// (PreparedModel::with_shader_data) and second UV set. An absent stream
// has offset zero and its vertices read zero.
const SCENE_MESH_WORDS:u32=12u;
const SCENE_MESH_VERTICES:u32=0u;
const SCENE_MESH_INDICES:u32=1u;
const SCENE_MESH_MATERIAL_WORD:u32=2u;
const SCENE_MESH_FIRST_VERTEX:u32=3u;
const SCENE_MESH_UV_RECT:u32=4u;
const SCENE_MESH_SECTIONS:u32=8u;
const SCENE_MESH_SECTION_COUNT:u32=9u;
const SCENE_MESH_SHADER_DATA:u32=10u;
const SCENE_MESH_UV1:u32=11u;
// A mesh's second UV set: the rectangle its packed UVs span (min in xy,
// extent in zw), then a word a vertex, packed as its first set's is
// (packed_vertex_uv).
const SCENE_UV1_RECT:u32=0u;
const SCENE_UV1_VERTICES:u32=4u;
// A vertex's shader data: four f32 words.
const SCENE_SHADER_DATA_WORDS:u32=4u;
// A section table entry's: a leaf of the mesh's range hierarchy, at most
// SECTION_VERTICES / 3 triangles in the mesh's own order: its bounds in the
// model's space, min then max, its first index, relative to its mesh's
// indices, and its triangles, with SCENE_SECTION_PAIRED where they pair
// (scene::rays::model::SECTION_PAIRED).
const SCENE_SECTION_WORDS:u32=8u;
const SCENE_SECTION_MIN:u32=0u;
const SCENE_SECTION_MAX:u32=3u;
const SCENE_SECTION_FIRST_INDEX:u32=6u;
const SCENE_SECTION_TRIANGLES:u32=7u;
const SCENE_SECTION_PAIRED:u32=2147483648u;
// A material record's: its values (material.wgsl's Material, each member's
// word, its maps' sampler states among them), then its textures' image words,
// its binding flags, the word of its map bindings past the
// record's sixteen (material_more_map_*) and each map binding's transform
// (map_uv.wgsl's MapUv, SCENE_MAP_UV_WORDS each, its rows' words).
const SCENE_MATERIAL_BASE:u32=0u;
const SCENE_MATERIAL_EMISSION:u32=4u;
const SCENE_MATERIAL_ENVIRONMENT_SCALE:u32=7u;
const SCENE_MATERIAL_METALLIC:u32=8u;
const SCENE_MATERIAL_ROUGHNESS:u32=9u;
const SCENE_MATERIAL_COAT:u32=10u;
const SCENE_MATERIAL_COAT_ROUGHNESS:u32=11u;
const SCENE_MATERIAL_NORMAL_SCALE:u32=12u;
const SCENE_MATERIAL_BUMP_SCALE:u32=13u;
const SCENE_MATERIAL_ANISOTROPY_STRENGTH:u32=14u;
const SCENE_MATERIAL_ANISOTROPY_ROTATION:u32=15u;
const SCENE_MATERIAL_ALPHA_CUTOFF:u32=16u;
const SCENE_MATERIAL_VISIBILITY_GROUP:u32=17u;
const SCENE_MATERIAL_FLAGS:u32=18u;
const SCENE_MATERIAL_OCCLUSION_STRENGTH:u32=19u;
const SCENE_MATERIAL_SPECULAR_F0:u32=20u;
const SCENE_MATERIAL_SPECULAR:u32=23u;
const SCENE_MATERIAL_NORMAL_LAYERS:u32=24u;
const SCENE_MATERIAL_MAPS:u32=32u;
const SCENE_MATERIAL_COAT_NORMAL_SCALE:u32=33u;
const SCENE_MATERIAL_IRIDESCENCE:u32=34u;
const SCENE_MATERIAL_IRIDESCENCE_IOR:u32=35u;
const SCENE_MATERIAL_IRIDESCENCE_THICKNESS:u32=36u;
const SCENE_MATERIAL_MAP_UV_BITS:u32=38u;
const SCENE_MATERIAL_TOON_SHADOW:u32=39u;
const SCENE_MATERIAL_ATTENUATION:u32=40u;
const SCENE_MATERIAL_TRANSMISSION:u32=43u;
const SCENE_MATERIAL_THICKNESS:u32=44u;
const SCENE_MATERIAL_IOR:u32=45u;
const SCENE_MATERIAL_DISPERSION:u32=46u;
const SCENE_MATERIAL_TOON_RIM:u32=47u;
const SCENE_MATERIAL_SHEEN:u32=48u;
const SCENE_MATERIAL_SHEEN_ROUGHNESS:u32=51u;
const SCENE_MATERIAL_DIFFUSE_TRANSMISSION_COLOR:u32=52u;
const SCENE_MATERIAL_DIFFUSE_TRANSMISSION:u32=55u;
const SCENE_MATERIAL_MAP_SAMPLERS:u32=56u;
const SCENE_MATERIAL_TEXTURES:u32=60u;
const SCENE_MATERIAL_BINDING_FLAGS:u32=79u;
const SCENE_MATERIAL_MORE_MAPS:u32=80u;
const SCENE_MATERIAL_MAP_UVS:u32=81u;
const SCENE_MAP_UV_WORDS:u32=8u;
const SCENE_MAP_UV_U:u32=0u;
const SCENE_MAP_UV_V:u32=4u;
// A normal layer's (material.wgsl's NormalLayer): its words, each member's
// word.
const SCENE_NORMAL_LAYER_WORDS:u32=4u;
const SCENE_NORMAL_LAYER_CYCLES:u32=0u;
const SCENE_NORMAL_LAYER_SCALE:u32=2u;
const SCENE_NORMAL_LAYER_STRENGTH:u32=3u;
// Each texture's index in the record's texture words: the first
// SCENE_TEXTURES, which `SceneMaterial::textures` holds for every hit, then
// the occlusion and specular maps', which a hit reads only where the
// record's bit says the map is in effect (scene_material_texture).
const SCENE_TEXTURES:u32=16u;
const SCENE_TEXTURE_BASE:u32=0u;
const SCENE_TEXTURE_METALLIC_ROUGHNESS:u32=1u;
const SCENE_TEXTURE_EMISSION:u32=2u;
const SCENE_TEXTURE_NORMAL:u32=3u;
const SCENE_TEXTURE_BUMP:u32=4u;
const SCENE_TEXTURE_ANISOTROPY:u32=5u;
const SCENE_TEXTURE_CLEARCOAT:u32=6u;
const SCENE_TEXTURE_COAT_ROUGHNESS:u32=7u;
const SCENE_TEXTURE_COAT_NORMAL:u32=8u;
const SCENE_TEXTURE_IRIDESCENCE:u32=9u;
const SCENE_TEXTURE_IRIDESCENCE_THICKNESS:u32=10u;
const SCENE_TEXTURE_SHEEN_COLOR:u32=11u;
const SCENE_TEXTURE_SHEEN_ROUGHNESS:u32=12u;
const SCENE_TEXTURE_DIFFUSE_TRANSMISSION:u32=13u;
const SCENE_TEXTURE_DIFFUSE_TRANSMISSION_COLOR:u32=14u;
const SCENE_TEXTURE_THICKNESS:u32=15u;
const SCENE_TEXTURE_OCCLUSION:u32=16u;
const SCENE_TEXTURE_SPECULAR:u32=17u;
const SCENE_TEXTURE_SPECULAR_COLOR:u32=18u;
// A leaf primitive's inline geometry and identity: precomputed (v0, e1, e2)
// in model space plus (mesh, triangle), eliminating dependent index/vertex
// pointer chases during traversal.
const SCENE_BVH_PRIMITIVE_WORDS:u32=11u;
const SCENE_BVH_PRIMITIVE_V0:u32=0u;
const SCENE_BVH_PRIMITIVE_MESH:u32=3u;
const SCENE_BVH_PRIMITIVE_E1:u32=4u;
const SCENE_BVH_PRIMITIVE_TRIANGLE:u32=7u;
const SCENE_BVH_PRIMITIVE_E2:u32=8u;
