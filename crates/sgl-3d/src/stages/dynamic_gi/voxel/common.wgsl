// Each dirty brick is a distinct logical 8^3 tile. The binding window
// advances in whole batches while scratch starts at zero each time.
struct DirtyBrick { base:vec3<u32>, cascade:u32 }
@group(0) @binding(0) var<uniform> grid:VoxelGiUniform;
@group(0) @binding(1) var<storage,read> bricks:array<DirtyBrick>;
@group(0) @binding(2) var<storage,read_write> sums:array<atomic<u32>>;

// Nine two-word sums: covered area, emitting area, caster area, albedo RGB and
// emission RGB (scaled by 256 for sub-integer slivers). Each HDR term
// is below 2^40, giving >16.7M full-coverage max-HDR (65408) triangles
// per voxel face before 64-bit wrap. Resolve runs after all carries.
// Two extra words bound the closest emitting depth and farthest
// non-emitting depth along the signed face.
const VOXEL_SUM_WORDS=20u;
fn scratch_base(b:u32,q:vec3<u32>)->u32 {
 return VOXEL_SUM_WORDS*VOXEL_FACES*(q.x+VOXEL_BRICK*(q.y+VOXEL_BRICK*(q.z+VOXEL_BRICK*b)));
}
const AREA_UNITS=65535.;

// One slot for every possible 64-triangle section chunk and brick in this batch.
// Flatten the rows of the indirect dispatch at WebGPU's default limit.
const VOXEL_ROWS=65535u;
const VOXEL_TRI_GROUP=64u;
const LARGE_JOB_CAPACITY=65536u;
struct SectionRef { object:u32, mesh:u32, section:u32, displaced:u32 }
struct SectionList { count:u32, items:array<SectionRef> }
// Allow roundoff in transformed cell bounds and projected edge products.
const VOXEL_EPS=16.*1.192092896e-7;
struct BrickJobs { count:atomic<u32>, pairs:array<vec2<u32>> }
struct VoxelDispatches {
 tri_x:u32, tri_y:u32, tri_z:u32, pad0:u32,
 large_x:u32, large_y:u32, large_z:u32, pad1:u32,
}
@group(0) @binding(4) var<storage,read> sections:SectionList;
@group(0) @binding(6) var<storage,read_write> jobs:BrickJobs;
@group(0) @binding(7) var<storage,read_write> large_jobs:BrickJobs;
