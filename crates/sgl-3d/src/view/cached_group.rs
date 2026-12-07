//! A bind group kept across frames while it binds the same resources, which
//! stages lay out for their own passes. Their resources change only at a
//! resize, a history swap or a new input, so making their groups every frame
//! only costs encode time.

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

/// One bind group of `layout`, remade only when an entry binds a resource
/// it does not: a reallocated target, the other half of a history pair or
/// another input.
pub(crate) struct CachedGroup {
    layout: wgpu::BindGroupLayout,
    bound: Vec<(u32, Bound)>,
    /// The generation of the acceleration structures `group` binds.
    structures: Option<u64>,
    group: Option<wgpu::BindGroup>,
}

impl CachedGroup {
    pub fn new(layout: wgpu::BindGroupLayout) -> Self {
        Self {
            layout,
            bound: Vec::new(),
            structures: None,
            group: None,
        }
    }

    /// Another group of the same layout, binding nothing yet.
    pub fn sibling(&self) -> Self {
        Self::new(self.layout.clone())
    }

    /// The retained handle, for tests observing actual allocation and invalidation.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub(crate) fn cached(&self) -> Option<&wgpu::BindGroup> {
        self.group.as_ref()
    }

    /// Lets go of the group and what it binds, so that they live no longer
    /// than their owners keep them; the next `get` makes the group again.
    pub fn forget(&mut self) {
        self.bound.clear();
        self.structures = None;
        self.group = None;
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
        let current = self.group.is_some() && self.structures == structures && {
            let mut bound = self.bound.iter();
            entries.clone().all(|(binding, resource)| {
                bound.next().is_some_and(|(bound_binding, bound)| {
                    *bound_binding == binding && bound.binds(&resource)
                })
            }) && bound.next().is_none()
        };
        if !current {
            self.bound.clear();
            self.bound.extend(
                entries.clone().map(|(binding, resource)| {
                    (binding, Bound::new(&resource, structures.is_some()))
                }),
            );
            self.structures = structures;
            let entries: Vec<_> = entries
                .map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource })
                .collect();
            self.group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.layout,
                entries: &entries,
            }));
        }
        self.group.as_ref().unwrap()
    }
}
