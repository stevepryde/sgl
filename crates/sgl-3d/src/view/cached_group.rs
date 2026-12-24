//! A bind group kept across frames while it binds the same resources, which
//! stages lay out for their own passes. Their resources change only at a
//! resize or a new input, or alternate between two frames' targets, so
//! making their groups every frame only costs encode time.

/// The `N` entries `parts` yields, on the stack: a group's entries joined
/// from lists a stage shares between its groups, gathered without
/// allocating (AR-14).
///
/// # Panics
///
/// Where `parts` yields fewer than `N`.
pub(crate) fn joined<'a, const N: usize>(
    parts: impl IntoIterator<Item = (u32, wgpu::BindingResource<'a>)>,
) -> [(u32, wgpu::BindingResource<'a>); N] {
    let mut parts = parts.into_iter();
    std::array::from_fn(|_| parts.next().expect("as many entries as the group binds"))
}

/// What one entry binds, by identity.
enum Bound {
    View(wgpu::TextureView),
    Sampler(wgpu::Sampler),
    Buffer(wgpu::Buffer, wgpu::BufferAddress, Option<wgpu::BufferSize>),
    /// An acceleration structure the group's `structures` generation names
    /// (`CachedGroup::get_from`).
    Structure,
    /// An array or other binding, which is never reused.
    Other,
}

impl Bound {
    /// What `resource` binds; an acceleration structure by the generation
    /// the caller names, where it names one (`named`).
    fn new(resource: &wgpu::BindingResource<'_>, named: bool) -> Self {
        match resource {
            wgpu::BindingResource::TextureView(view) => Self::View((*view).clone()),
            wgpu::BindingResource::Sampler(sampler) => Self::Sampler((*sampler).clone()),
            wgpu::BindingResource::Buffer(binding) => {
                Self::Buffer(binding.buffer.clone(), binding.offset, binding.size)
            }
            wgpu::BindingResource::AccelerationStructure(_) if named => Self::Structure,
            _ => Self::Other,
        }
    }

    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::View(a), Self::View(b)) => a == b,
            (Self::Sampler(a), Self::Sampler(b)) => a == b,
            (Self::Buffer(a, ao, asize), Self::Buffer(b, bo, bsize)) => {
                a == b && ao == bo && asize == bsize
            }
            (Self::Structure, Self::Structure) => true,
            _ => false,
        }
    }

    fn binds(&self, resource: &wgpu::BindingResource<'_>) -> bool {
        match (self, resource) {
            (Self::View(bound), wgpu::BindingResource::TextureView(view)) => bound == *view,
            (Self::Sampler(bound), wgpu::BindingResource::Sampler(sampler)) => bound == *sampler,
            (Self::Buffer(buffer, offset, size), wgpu::BindingResource::Buffer(binding)) => {
                buffer == binding.buffer && *offset == binding.offset && *size == binding.size
            }
            (Self::Structure, wgpu::BindingResource::AccelerationStructure(_)) => true,
            _ => false,
        }
    }
}

/// How many uses in a row one of an `Alternating`'s values may have before
/// it lets go of the other: more than a frame whose inputs alternate uses its
/// value (twice, in the incident radiance and in the composite), and no more,
/// so that inputs that stopped alternating are soon released.
const IDLE_USES: u8 = 3;

/// Up to two values, each kept with the inputs `K` it was made from: what a
/// frame binds alternates where a target does (the view's depth, which the
/// next frame reads as its previous one, or a history pair), so the frames
/// that alternate them make nothing (AR-14). Once one has been used
/// `IDLE_USES` times running, its inputs no longer alternate and the other
/// goes, with what it binds.
pub(crate) struct Alternating<K, V> {
    /// The value used last comes first.
    kept: [Option<(K, V)>; 2],
    /// How many times running the first has been used.
    uses: u8,
}

impl<K, V> Default for Alternating<K, V> {
    fn default() -> Self {
        Self {
            kept: [None, None],
            uses: 0,
        }
    }
}

impl<K, V> Alternating<K, V> {
    /// The value made from inputs that `made_from` accepts, else the one
    /// `make` makes from the inputs beside it, in place of the one unused
    /// for longer.
    pub fn get(&mut self, made_from: impl Fn(&K) -> bool, make: impl FnOnce() -> (K, V)) -> &V {
        let holds = |kept: &Option<(K, V)>| kept.as_ref().is_some_and(|(key, _)| made_from(key));
        if holds(&self.kept[0]) {
            self.uses = self.uses.saturating_add(1);
            if self.uses >= IDLE_USES {
                self.kept[1] = None;
            }
        } else {
            self.kept.swap(0, 1);
            if !holds(&self.kept[0]) {
                self.kept[0] = Some(make());
            }
            self.uses = 1;
        }
        &self.kept[0].as_ref().expect("found or made above").1
    }

    /// Like `get`, but retains the alternate value across idle uses only while
    /// `keep_alternate(active_key, alternate_key)` holds; otherwise drops it
    /// immediately.
    pub fn get_retaining(
        &mut self,
        made_from: impl Fn(&K) -> bool,
        make: impl FnOnce() -> (K, V),
        keep_alternate: impl Fn(&K, &K) -> bool,
    ) -> &V {
        let holds = |kept: &Option<(K, V)>| kept.as_ref().is_some_and(|(key, _)| made_from(key));
        if !holds(&self.kept[0]) {
            self.kept.swap(0, 1);
            if !holds(&self.kept[0]) {
                self.kept[0] = Some(make());
            }
        }
        self.uses = 0;
        let active = &self.kept[0].as_ref().expect("found or made above").0;
        if self.kept[1]
            .as_ref()
            .is_some_and(|(other, _)| !keep_alternate(active, other))
        {
            self.kept[1] = None;
        }
        &self.kept[0].as_ref().expect("found or made above").1
    }

    /// The values it keeps, the one used last first.
    pub fn kept(&self) -> impl Iterator<Item = &V> {
        self.kept.iter().flatten().map(|(_, value)| value)
    }

    /// Lets go of both values and what they were made from.
    pub fn forget(&mut self) {
        *self = Self::default();
    }
}

/// What a group binds: each binding, its acceleration-structure generation,
/// and the generation of any alternating resource retained across idle frames.
struct BoundEntries {
    entries: Vec<(u32, Bound)>,
    structures: Option<u64>,
    alternating: Option<u64>,
}

fn entries_match<'a>(
    bound: &[(u32, Bound)],
    entries: impl Iterator<Item = (u32, wgpu::BindingResource<'a>)>,
) -> bool {
    let mut bound = bound.iter();
    entries.into_iter().all(|(binding, resource)| {
        bound.next().is_some_and(|(bound_binding, bound)| {
            *bound_binding == binding && bound.binds(&resource)
        })
    }) && bound.next().is_none()
}

fn make_group<'a>(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    entries: impl Iterator<Item = (u32, wgpu::BindingResource<'a>)> + Clone,
    structures: Option<u64>,
    alternating: Option<u64>,
) -> (BoundEntries, wgpu::BindGroup) {
    let bound = entries
        .clone()
        .map(|(binding, resource)| (binding, Bound::new(&resource, structures.is_some())))
        .collect();
    let entries: Vec<_> = entries
        .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    });
    (
        BoundEntries {
            entries: bound,
            structures,
            alternating,
        },
        group,
    )
}

/// A bind group of `layout`, made only when an entry binds a resource that
/// neither it nor the one it alternates with does: a reallocated target or
/// another input.
pub(crate) struct CachedGroup {
    layout: wgpu::BindGroupLayout,
    groups: Alternating<BoundEntries, wgpu::BindGroup>,
}

impl CachedGroup {
    pub fn new(layout: wgpu::BindGroupLayout) -> Self {
        Self {
            layout,
            groups: Alternating::default(),
        }
    }

    /// Another group of the same layout, binding nothing yet.
    pub fn sibling(&self) -> Self {
        Self::new(self.layout.clone())
    }

    /// The group used last, including
    /// when the pass is encoded after preparation.
    pub(crate) fn cached(&self) -> Option<&wgpu::BindGroup> {
        self.groups.kept().next()
    }

    /// Lets go of the group and what it binds, so that they live no longer
    /// than their owners keep them; the next `get` makes the group again.
    pub fn forget(&mut self) {
        self.groups.forget();
    }

    /// The group binding `entries` (binding, resource).
    pub fn get(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        entries: &[(u32, wgpu::BindingResource<'_>)],
    ) -> &wgpu::BindGroup {
        self.get_from(device, label, entries.iter().cloned(), None)
    }

    /// The group binding `entries`, retaining its alternate group across idle
    /// frames only while both groups belong to the same live `generation`
    /// (`Some`) and differ solely at `alternating_binding` (for example, a
    /// ping-ponging dynamic GI atlas across stationary frames, AR-14). Any
    /// change to another binding or to `generation` releases the stale
    /// alternate immediately.
    pub fn get_for_alternating<'a>(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        entries: impl Iterator<Item = (u32, wgpu::BindingResource<'a>)> + Clone,
        alternating_binding: u32,
        generation: Option<u64>,
    ) -> &wgpu::BindGroup {
        let layout = &self.layout;
        self.groups.get_retaining(
            |bound| {
                bound.structures.is_none()
                    && bound.alternating == generation
                    && entries_match(&bound.entries, entries.clone())
            },
            || make_group(device, layout, label, entries.clone(), None, generation),
            |active, other| {
                generation.is_some()
                    && active.structures == other.structures
                    && active.alternating == generation
                    && other.alternating == generation
                    && active.entries.len() == other.entries.len()
                    && active
                        .entries
                        .iter()
                        .zip(&other.entries)
                        .all(|((ab, av), (bb, bv))| {
                            ab == bb && (*ab == alternating_binding || av.same(bv))
                        })
            },
        )
    }

    /// The group binding the entries `entries` yields, in order, whose
    /// acceleration structures, which wgpu gives no identity a binding can
    /// keep, are those of generation `structures`: their owner's count of
    /// the structures it replaced, so that the group is remade only when it
    /// replaces one. With none, a group binding one is made again every
    /// time. A caller that joins or filters its entries
    /// hands them over without gathering them, so a frame that keeps the
    /// group allocates nothing (AR-14).
    pub fn get_from<'a>(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        entries: impl Iterator<Item = (u32, wgpu::BindingResource<'a>)> + Clone,
        structures: Option<u64>,
    ) -> &wgpu::BindGroup {
        let layout = &self.layout;
        self.groups.get(
            |bound| {
                bound.structures == structures
                    && bound.alternating.is_none()
                    && entries_match(&bound.entries, entries.clone())
            },
            || make_group(device, layout, label, entries.clone(), structures, None),
        )
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::{Alternating, IDLE_USES};

    /// Two inputs that alternate make two values and no more; once one is
    /// used alone the other is released, and a third replaces the one
    /// unused for longer.
    #[test]
    fn alternating_inputs_make_two_values_and_release_the_idle_one() {
        let mut values = Alternating::<u32, u32>::default();
        let mut made = 0;
        let mut get = |values: &mut Alternating<u32, u32>, input: u32| {
            values.get(
                |bound| *bound == input,
                || {
                    made += 1;
                    (input, made)
                },
            );
            made
        };
        assert_eq!(
            [0, 1, 0, 1, 0, 1].map(|input| get(&mut values, input))[5],
            2
        );
        assert_eq!(get(&mut values, 2), 3);
        assert_eq!(get(&mut values, 1), 3, "the value used last but one went");
        assert_eq!(
            get(&mut values, 0),
            4,
            "the value unused for longest stayed"
        );
        for _ in 0..IDLE_USES {
            get(&mut values, 0);
        }
        assert_eq!(values.kept().count(), 1, "an idle value is still held");
        values.forget();
        assert_eq!(values.kept().count(), 0);
    }

    #[test]
    fn alternating_get_retaining_keeps_only_matching_alternate() {
        // Key is (atlas_parity, grid_id, generation).
        let mut values = Alternating::<(u32, u32, Option<u64>), u32>::default();
        let mut made = 0;
        let mut get = |values: &mut Alternating<(u32, u32, Option<u64>), u32>,
                       key: (u32, u32, Option<u64>)| {
            values.get_retaining(
                |bound| *bound == key,
                || {
                    made += 1;
                    (key, made)
                },
                |active, other| active.2.is_some() && active.2 == other.2 && active.1 == other.1,
            );
            made
        };
        assert_eq!(get(&mut values, (0, 1, Some(1))), 1);
        assert_eq!(get(&mut values, (1, 1, Some(1))), 2);
        // Stationary across more than IDLE_USES keeps the alternate parity.
        for _ in 0..(IDLE_USES + 5) {
            assert_eq!(get(&mut values, (1, 1, Some(1))), 2);
        }
        assert_eq!(values.kept().count(), 2);
        // Resuming motion reuses the alternate parity without recreating.
        assert_eq!(get(&mut values, (0, 1, Some(1))), 2);
        // Replacing a non-alternating input (e.g. LightGrid) drops the stale
        // alternate immediately even on stationary frames.
        assert_eq!(get(&mut values, (0, 2, Some(1))), 3);
        assert_eq!(values.kept().count(), 1);
        // Re-populate both parities, then disable (generation = None).
        assert_eq!(get(&mut values, (1, 2, Some(1))), 4);
        assert_eq!(values.kept().count(), 2);
        assert_eq!(get(&mut values, (0, 2, None)), 5);
        assert_eq!(values.kept().count(), 1);
    }
}
