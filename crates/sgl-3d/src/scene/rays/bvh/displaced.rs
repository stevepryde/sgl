//! Private portable geometry for a single displaced mesh.
use super::*;

/// One scene-wide builder for changing single-mesh positions. EqualCounts
/// has a fixed storage requirement for the life of the topology.
#[derive(Default)]
pub(crate) struct DisplacedBuild {
    pub upload: Vec<crate::shading::packed_vertex::PackedVertex>,
    triangles: Vec<Primitive<LeafPrimitive>>,
    leaves: Vec<u32>,
    pub words: Vec<u32>,
}

impl DisplacedBuild {
    pub fn capacity(indices: &[u32]) -> usize {
        words::<LeafPrimitive>(indices.len() / 3)
    }

    pub fn build(&mut self, positions: &[[f32; 3]], indices: &[u32], base: u32) -> u32 {
        self.build_positions(|i| positions[i], indices, base, 0.)
    }

    // GPU positions can move anywhere within the shader contract. Partition
    // once, with outward-rounded bounds and an inverse map after the leaves.
    pub fn build_positions(
        &mut self,
        position: impl Fn(usize) -> [f32; 3],
        indices: &[u32],
        base: u32,
        margin: f32,
    ) -> u32 {
        self.triangles.clear();
        self.triangles.extend(
            indices
                .chunks_exact(3)
                .enumerate()
                .map(|(triangle, indices)| {
                    let p = [0, 1, 2].map(|i| Vec3::from_array(position(indices[i] as usize)));
                    let lo = p[0].min(p[1]).min(p[2]);
                    let hi = p[0].max(p[1]).max(p[2]);
                    let (lo, hi) = if margin > 0. {
                        (
                            (lo - margin).map(f32::next_down),
                            (hi + margin).map(f32::next_up),
                        )
                    } else {
                        (lo, hi)
                    };
                    Primitive::new(lo, hi, LeafPrimitive::new(0, triangle as u32, p))
                }),
        );
        self.words.clear();
        let tree = append_primitives(
            &mut self.triangles,
            Split::EqualCounts,
            &mut self.words,
            &mut self.leaves,
            base,
        );
        if margin > 0. {
            let table = self.words.len();
            self.words.resize(table + indices.len() / 3, 0);
            let mut at = tree.interior_words;
            while at < table {
                let count = self.words[at];
                at += 1;
                for _ in 0..count {
                    let id = self.words[at + std::mem::offset_of!(LeafPrimitive, triangle) / 4];
                    self.words[table + id as usize] = base + at as u32;
                    at += std::mem::size_of::<LeafPrimitive>() / 4;
                }
            }
        }
        tree.rebased_root(0)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn displaced_rays_reuse_portable_tree_storage() {
    let mut positions: Vec<_> = (0..768)
        .map(|i| [(i % 16) as f32, (i / 16) as f32, 0.])
        .collect();
    let indices: Vec<_> = (0..768).collect();
    let mut build = DisplacedBuild::default();
    build.build(&positions, &indices, 10);
    for (i, point) in positions.iter_mut().enumerate() {
        point[2] = (i % 17) as f32;
    }
    assert_eq!(
        crate::test_support::allocations(|| {
            build.build(&positions, &indices, 10);
        }),
        0
    );
}
