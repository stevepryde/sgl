//! Primitives batched into meshes (`batch`): what merges, and the UV
//! precision a merged mesh's packed vertices keep.
use super::*;
use crate::asset::MaterialTexture;
use crate::shading::packed_vertex::{UvRect, pack_uv};

/// A triangle drawn with `material`, its corners at height `z` with `uvs`
/// in the UV set `set`.
fn triangle(material: usize, z: f32, set: UvSet, uvs: [[f32; 2]; 3]) -> (BatchKey, CpuMesh) {
    let vertices = [[0., 0.], [1., 0.], [0., 1.]]
        .into_iter()
        .zip(uvs)
        .map(|([x, y], uv)| Vertex {
            position: [x, y, z],
            normal: [0., 0., 1.],
            tangent: [0.; 4],
            uv: if set == UvSet::Uv0 { uv } else { [0.; 2] },
            uv1: if set == UvSet::Uv1 { uv } else { [0.; 2] },
            lightmap_uv: [0.; 2],
            lightmap_bounds: [0., 0., 1., 1.],
            color: [1.; 4],
        })
        .collect();
    let key = BatchKey {
        material,
        skinned: false,
        morphed: None,
    };
    let mesh = CpuMesh {
        vertices,
        indices: vec![0, 1, 2],
        material,
        deformation: MeshDeformation::default(),
    };
    (key, mesh)
}

/// A material whose base map samples `set`, or one with no map.
fn material(set: Option<UvSet>) -> Material {
    Material {
        base_texture: set.map(|uv_set| MaterialTexture {
            uv_set,
            ..MaterialTexture::new(0)
        }),
        ..Material::default()
    }
}

/// `vertex`'s UV in `set` as the ray source reads it back: packed across
/// its mesh's rectangle, then `min + fraction * extent`
/// (packed_vertex.wgsl's `packed_vertex_uv`).
fn round_trip(vertex: &Vertex, set: UvSet, rect: &UvRect) -> [f32; 2] {
    let uv = if set == UvSet::Uv0 {
        vertex.uv
    } else {
        vertex.uv1
    };
    let word = pack_uv(uv, rect);
    let fraction = |half: u32| f64::from(half) / 65535.;
    [0, 1].map(|axis| {
        (f64::from(rect.min[axis])
            + fraction(word >> (16 * axis) & 0xffff) * f64::from(rect.extent[axis])) as f32
    })
}

const UNIT: [[f32; 2]; 3] = [[0.1234567, 0.25], [0.987654, 0.5], [0.5, 0.876543]];
const TILED: [[f32; 2]; 3] = [[0., 0.], [200., 0.], [0., 200.]];

// Plausible defect: a primitive tiled 200 times and one in [0, 1] of one
// material merged into one mesh, whose packed UVs then span 200 units, so
// the unit primitive's coordinates round to steps of 200 / 65535, three
// texels of a 1024-texel map. The oracle is the precision a map needs: a
// unit primitive's UV read back from the ray source within a sixteenth of a
// texel of that map (1 / 16384), on either UV set its material samples;
// and no triangle lost or doubled by the split.
#[test]
fn a_tiled_primitive_does_not_coarsen_a_unit_ones_uvs() {
    for set in [UvSet::Uv0, UvSet::Uv1] {
        let meshes = vec![triangle(0, 0., set, TILED), triangle(0, 1., set, UNIT)];
        let batched = batch(meshes, &[material(Some(set))]);
        let triangles: usize = batched.iter().map(|mesh| mesh.indices.len() / 3).sum();
        assert_eq!(triangles, 2, "{set:?}");
        let mut unit_vertices = 0;
        for mesh in &batched {
            let rect = UvRect::of(mesh.vertices.iter().map(|vertex| match set {
                UvSet::Uv0 => vertex.uv,
                UvSet::Uv1 => vertex.uv1,
            }));
            for vertex in mesh
                .vertices
                .iter()
                .filter(|vertex| vertex.position[2] == 1.)
            {
                unit_vertices += 1;
                let read = round_trip(vertex, set, &rect);
                let given = UNIT[unit_vertices - 1];
                for axis in 0..2 {
                    let off = (read[axis] - given[axis]).abs();
                    assert!(
                        off <= 1. / 16384.,
                        "{set:?}: {given:?} read back as {read:?} across {rect:?}"
                    );
                }
            }
        }
        assert_eq!(unit_vertices, 3, "{set:?}");
    }
}

// Plausible defect: batches split where merging costs no precision a map
// can show, which multiplies a model's draw calls: atlas islands of one
// material within [0, 1], primitives whose spans are within twice each
// other's, or a material that samples no map, whose UVs nothing reads. The
// oracle is the batching rule's purpose, one mesh a material where nothing
// is lost: each pair merges into one mesh.
#[test]
fn primitives_merge_where_their_uvs_lose_nothing() {
    let island = |at: f32| [[at, at], [at + 0.1, at], [at, at + 0.1]];
    let wide = |span: f32| [[0., 0.], [span, 0.], [0., span]];
    let cases = [
        ("atlas islands", Some(UvSet::Uv0), island(0.), island(0.9)),
        (
            "spans within twice",
            Some(UvSet::Uv0),
            wide(150.),
            wide(200.),
        ),
        ("within four units", Some(UvSet::Uv0), wide(4.), island(0.)),
        ("no map", None, TILED, UNIT),
        ("the other set's map", Some(UvSet::Uv1), TILED, UNIT),
    ];
    for (label, sampled, first, second) in cases {
        let meshes = vec![
            triangle(0, 0., UvSet::Uv0, first),
            triangle(0, 1., UvSet::Uv0, second),
        ];
        let batched = batch(meshes, &[material(sampled)]);
        assert_eq!(batched.len(), 1, "{label}");
        assert_eq!(batched[0].indices, [0, 1, 2, 3, 4, 5], "{label}");
    }
}
