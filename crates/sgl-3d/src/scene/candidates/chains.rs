//! The level chains: a record per model and mesh with registered
//! alternatives (`Scene::set_mesh_lods`), each level's bounds, error and
//! mesh record word, which the instance cull chooses a level of detail from.
use super::mirror::Mirror;
use crate::content::identity::ModelId;
use crate::shading::culling::{ChainLevel, LodChain, MAX_MESH_LODS, NO_CHAIN};
use rustc_hash::FxHashMap;

pub(crate) struct Chains {
    by_mesh: FxHashMap<(ModelId, usize), u32>,
    /// Indices of removed chains, for reuse.
    free: Vec<u32>,
    records: Mirror<LodChain>,
    capacity: u64,
}

const EMPTY: LodChain = LodChain {
    levels: [ChainLevel {
        bounds_min: [0.; 3],
        error: 0.,
        bounds_max: [0.; 3],
        mesh: 0,
    }; MAX_MESH_LODS],
    bounds_min: [0.; 3],
    count: 0,
    bounds_max: [0.; 3],
    padding: 0,
};

impl Chains {
    pub fn fits(&self, model: ModelId, mesh: usize) -> bool {
        self.by_mesh.contains_key(&(model, mesh))
            || !self.free.is_empty()
            || (self.records.len() as u64) < self.capacity
    }

    pub fn new(binding: u64) -> Self {
        Self {
            capacity: binding / size_of::<LodChain>() as u64,
            by_mesh: FxHashMap::default(),
            free: Vec::new(),
            records: Mirror::new("level of detail chains"),
        }
    }

    /// Mesh `mesh` of `model`'s chain, or `NO_CHAIN`.
    pub fn of(&self, model: ModelId, mesh: usize) -> u32 {
        self.by_mesh
            .get(&(model, mesh))
            .copied()
            .unwrap_or(NO_CHAIN)
    }

    /// Sets mesh `mesh` of `model`'s alternatives to `levels`, detailed to
    /// coarse, at most `MAX_MESH_LODS`, with the union of their bounds; none
    /// removes its chain.
    pub fn set(&mut self, model: ModelId, mesh: usize, levels: &[ChainLevel]) {
        if levels.is_empty() {
            if let Some(index) = self.by_mesh.remove(&(model, mesh)) {
                self.free.push(index);
            }
            return;
        }
        let index = match self.by_mesh.get(&(model, mesh)) {
            Some(&index) => index,
            None => {
                let index = self.free.pop().unwrap_or(self.records.len() as u32);
                self.by_mesh.insert((model, mesh), index);
                index
            }
        };
        let mut chain = EMPTY;
        chain.levels[..levels.len()].copy_from_slice(levels);
        chain.count = levels.len() as u32;
        chain.bounds_min = [f32::INFINITY; 3];
        chain.bounds_max = [f32::NEG_INFINITY; 3];
        for level in levels {
            for axis in 0..3 {
                chain.bounds_min[axis] = chain.bounds_min[axis].min(level.bounds_min[axis]);
                chain.bounds_max[axis] = chain.bounds_max[axis].max(level.bounds_max[axis]);
            }
        }
        self.records.set(index, chain, EMPTY);
    }

    /// Removes `model`'s chains: its geometry was replaced, or it was
    /// removed.
    pub fn remove_model(&mut self, model: ModelId) {
        let free = &mut self.free;
        self.by_mesh.retain(|&(owner, _), &mut index| {
            let keep = owner != model;
            if !keep {
                free.push(index);
            }
            keep
        });
    }

    /// The chain records' buffer.
    pub fn buffer(&self) -> &wgpu::Buffer {
        self.records.buffer()
    }

    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        self.records.upload(device, queue);
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub fn bytes(&self) -> u64 {
        self.records.bytes()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn scatter_shared_chain_limit_is_atomic_and_reuses_freed_slots() {
    use crate::{Scene, SceneError, lod::MeshLod, test_support};
    let Some((_, d, q)) = test_support::counted_device_choosing(|_, limits| {
        limits.max_storage_buffer_binding_size = 4 << 20;
        wgpu::Features::empty()
    }) else {
        return;
    };
    let mut scene = Scene::new(&d, &q);
    let [model, other, lod] =
        std::array::from_fn(|_| scene.add_asset(&d, &q, test_support::cube()).unwrap().model);
    // Fill the mirror directly to avoid preparing thousands of unrelated GPU models.
    let chains = &mut scene.candidates.chains;
    for mesh in 1..=14562 {
        chains.set(model, mesh, &EMPTY.levels[..1]);
    }
    let level = |model| {
        vec![MeshLod {
            model,
            mesh: 0,
            max_error: 0.,
        }]
    };
    scene.set_mesh_lods(model, 0, level(lod)).unwrap();
    scene.test_frame(&d, &q);
    assert!(matches!(
        scene.set_mesh_lods(other, 0, level(model)),
        Err(SceneError::DeviceLimit)
    ));
    assert!(scene.drawn_model(other).meshes[0].lods.is_empty());
    assert_eq!(scene.drawn_model(model).lod_uses, 0);
    scene.set_mesh_lods(model, 0, level(other)).unwrap();
    scene.remove_model(lod).unwrap();
    scene.set_mesh_lods(model, 0, vec![]).unwrap();
    scene.set_mesh_lods(other, 0, level(model)).unwrap();
    scene.test_frame(&d, &q);
}
