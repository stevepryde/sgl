//! Each view binds its own uniform alongside the scene's textures. Retire
//! these groups from either owner, including while the other is idle.
use super::{Id, MAX_GROUPS, Scene};
use crate::shading::fog::MAX_FIELDS;
use std::sync::{Arc, Mutex, Weak};

type Key = [Id; MAX_FIELDS];
type Groups = Mutex<Vec<(Key, wgpu::BindGroup)>>;

#[derive(Default)]
pub(super) struct Consumers(Mutex<Vec<Weak<Groups>>>);

impl Consumers {
    fn attach(&self, groups: &Arc<Groups>) {
        let mut views = self.0.lock().unwrap();
        views.retain(|view| view.strong_count() != 0);
        views.push(Arc::downgrade(groups));
    }

    fn retain(&mut self, keep: impl Fn(&Key) -> bool) {
        self.0.get_mut().unwrap().retain(|view| {
            let Some(view) = view.upgrade() else {
                return false;
            };
            view.lock().unwrap().retain(|(ids, _)| keep(ids));
            true
        });
    }

    pub(super) fn evict(&mut self, id: Id) {
        self.retain(|ids| !ids.contains(&id));
    }

    pub(super) fn clear(&mut self) {
        self.retain(|_| false);
    }
}

impl Drop for Consumers {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Most recently selected first. Keys include the registration generation
/// and padding bindings, so a reused registry slot never revives a group.
pub(crate) struct FogGroups {
    scene: u64,
    groups: Arc<Groups>,
}

impl FogGroups {
    pub fn new(scene: &Scene) -> Self {
        let groups = Arc::default();
        scene.fields.fog.attach(&groups);
        Self {
            scene: scene.id,
            groups,
        }
    }

    pub fn get(
        &mut self,
        scene: &Scene,
        create: impl FnOnce(Key) -> wgpu::BindGroup,
    ) -> wgpu::BindGroup {
        if self.scene != scene.id {
            *self = Self::new(scene);
        }
        let fields = &scene.transient.fog_fields;
        let ids = std::array::from_fn(|i| fields.get(i).unwrap_or(&fields[0]).texture);
        let mut groups = self.groups.lock().unwrap();
        let index = groups
            .iter()
            .position(|(key, _)| *key == ids)
            .unwrap_or_else(|| {
                if groups.len() == MAX_GROUPS {
                    groups.pop();
                }
                groups.push((ids, create(ids)));
                groups.len() - 1
            });
        groups[..=index].rotate_right(1);
        groups[0].1.clone()
    }
}
