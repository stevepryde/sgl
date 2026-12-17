//! Tracing programs specialise to the prepared scene. All hardware
//! programs share the same layouts and group 3 cache, including across
//! changes of coverage and a candidate compilation failure.
use super::cached_group::CachedGroup;
use super::frame::HardwareRays;
use crate::shading::bind::LitLayout;
use crate::shading::{self, Module, RayQueryForm};
use crate::view::compile::{Compiled, Compiler, Creation, Creator, SharedModule};
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::WasmNotSend;

/// The hardware path's form on the renderer's device (the architecture's
/// Hardware ray tracing, *Candidate form*): its backend's
/// (`RayQueryForm::of_backend`) until a tracing program of the candidate
/// form fails to compile or validate, then the baseline, sticky, since the
/// same programs would fail again.
pub(crate) struct DeviceRayForm {
    backend: RayQueryForm,
    /// Why the candidate form failed, once it did: set by whichever thread
    /// compiled the failing program.
    failure: Arc<OnceLock<String>>,
}

impl DeviceRayForm {
    /// The form a device whose backend runs `backend` takes until it fails.
    pub fn new(backend: RayQueryForm) -> Self {
        Self {
            backend,
            failure: Arc::default(),
        }
    }

    /// The BLAS construction form, also the most complex query available.
    pub fn form(&self) -> RayQueryForm {
        if self.failure.get().is_some() {
            RayQueryForm::Baseline
        } else {
            self.backend
        }
    }

    /// Why the device fell back from the candidate form, once it did.
    pub fn failure(&self) -> Option<&str> {
        self.failure.get().map(String::as_str)
    }
}

/// The query used this frame can be simpler than the form the device
/// built its BLASes for. None in the cache key means software only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct HardwareProgram {
    query: RayQueryForm,
    portable: bool,
}

impl HardwareProgram {
    fn of(rays: HardwareRays<'_>) -> Self {
        Self {
            query: if rays.coverage.masked_in_tlas {
                rays.device_form.form()
            } else {
                RayQueryForm::Baseline
            },
            portable: rays.coverage.portable,
        }
    }

    fn candidates(self) -> bool {
        self.query == RayQueryForm::Candidates
    }

    fn root(self) -> &'static Module {
        if self.portable {
            shading::ray_trace_root(Some(self.query))
        } else {
            self.query.tlas_root()
        }
    }
}

struct PortableBindings {
    layout: wgpu::PipelineLayout,
    sets: Vec<CachedGroup>,
}

struct HardwareBindings {
    layout: wgpu::PipelineLayout,
    groups: Arc<Mutex<TraceGroups>>,
}

struct TraceGroups {
    generation: Option<u64>,
    sets: Vec<CachedGroup>,
}

impl crate::scene::rays::acceleration::TlasBinding for Mutex<TraceGroups> {
    fn forget_tlas(&self, generation: u64) {
        let mut cache = self
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.generation == Some(generation) {
            cache.sets.iter_mut().for_each(CachedGroup::forget);
            cache.generation = None;
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct TraceProgram {
    hardware: Option<HardwareProgram>,
    pub observed: bool,
}

pub(crate) type TracePipelines<K, P = wgpu::ComputePipeline> =
    HashMap<(K, TraceProgram), Compiled<P>>;

/// A tracing stage's programs, one for each path a frame took.
pub(crate) struct TracePaths {
    label: &'static str,
    root: &'static Module,
    /// The stage's group 3 bindings.
    entries: Vec<wgpu::BindGroupLayoutEntry>,
    /// Its groups 0 and 1: the lit layout and the scene's.
    layouts: [wgpu::BindGroupLayout; 2],
    shaders: HashMap<Option<HardwareProgram>, SharedModule>,
    portable: Option<PortableBindings>,
    hardware: Option<HardwareBindings>,
    #[cfg(feature = "diagnostics")]
    observation: Option<Observation>,
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Observation {
    // A full queue skips the dispatch but keeps the warmed resources.
    active: bool,
    portable: Option<PortableBindings>,
    hardware: Option<HardwareBindings>,
    costs: Vec<super::ray_observation::Costs>,
}

/// `create`'s result and the first compile, validation or internal error
/// it raised, from error scopes around it, popped at once by polling, as
/// native wgpu reports a scope's errors when it is popped. A scope still
/// pending reports an error too: only native devices trace in hardware.
fn scoped<T>(device: &wgpu::Device, create: impl FnOnce() -> T) -> (T, Option<String>) {
    fn popped(scope: wgpu::ErrorScopeGuard) -> Option<String> {
        let mut error = std::pin::pin!(scope.pop());
        match error
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
        {
            std::task::Poll::Ready(error) => error.map(|error| error.to_string()),
            std::task::Poll::Pending => Some("the error scope did not resolve".into()),
        }
    }
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let created = create();
    let internal = popped(internal);
    let validation = popped(validation);
    (created, validation.or(internal))
}

impl TracePaths {
    /// Lets go of the groups that bind the view's targets, which its
    /// resize replaced (#1007); the next frame that runs it makes them
    /// again.
    pub fn forget_inputs(&mut self) {
        #[cfg(feature = "diagnostics")]
        self.observe(false, false);
        if let Some(path) = &mut self.portable {
            for group in &mut path.sets {
                group.forget();
            }
        }
        if let Some(path) = &mut self.hardware {
            for group in &mut path.groups.lock().unwrap().sets {
                group.forget();
            }
        }
    }

    /// The programs of the stage whose shader's root is `root`, which binds
    /// `lit` at group 0, `scene` at group 1 and `entries` at group 3.
    pub fn new(
        label: &'static str,
        root: &'static Module,
        entries: &[wgpu::BindGroupLayoutEntry],
        lit: &LitLayout,
        scene: &wgpu::BindGroupLayout,
    ) -> Self {
        Self {
            label,
            root,
            entries: entries.to_vec(),
            layouts: [lit.layout.clone(), scene.clone()],
            shaders: HashMap::new(),
            portable: None,
            hardware: None,
            #[cfg(feature = "diagnostics")]
            observation: None,
        }
    }

    #[cfg(feature = "diagnostics")]
    pub fn observe(&mut self, enabled: bool, ready: bool) {
        if enabled {
            self.observation.get_or_insert_with(Default::default).active = ready;
        } else {
            self.observation = None;
        }
    }

    #[cfg(feature = "diagnostics")]
    pub fn costs(&mut self, set: usize) -> Option<&mut super::ray_observation::Costs> {
        self.observation
            .as_mut()
            .filter(|obs| obs.active)?
            .costs
            .get_mut(set)
    }

    #[cfg(feature = "diagnostics")]
    pub fn prepare_costs(
        &mut self,
        device: &wgpu::Device,
        pipeline: &wgpu::ComputePipeline,
        set: usize,
        groups: u32,
        records: u32,
    ) {
        let Some(obs) = &mut self.observation else {
            return;
        };
        if let Some(old) = obs.costs.get(set) {
            let size = old.view.texture().size();
            if size.width * size.height >= groups {
                return;
            }
            obs.costs.truncate(set);
        }
        obs.costs.push(super::ray_observation::Costs::new(
            device, pipeline, groups, records,
        ));
    }

    fn create_layouts(
        &self,
        device: &wgpu::Device,
        hardware: bool,
        observed: bool,
    ) -> (wgpu::PipelineLayout, wgpu::BindGroupLayout) {
        let mut entries = self.entries.clone();
        #[cfg(feature = "diagnostics")]
        if observed {
            entries.push(super::ray_observation::entry());
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = observed;
        if hardware {
            entries.push(shading::bind::tlas_entry());
        }
        let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(self.label),
            entries: &entries,
        });
        let [lit, scene] = &self.layouts;
        let maps = shading::bind::ray_maps::layout(device);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(self.label),
            bind_group_layouts: &[Some(lit), Some(scene), maps.as_ref(), Some(&group)],
            immediate_size: 0,
        });
        (layout, group)
    }

    fn portable_bindings(
        &mut self,
        device: &wgpu::Device,
        observed: bool,
    ) -> &mut PortableBindings {
        let needs = {
            #[cfg(feature = "diagnostics")]
            {
                if observed {
                    self.observation.as_ref().unwrap().portable.is_none()
                } else {
                    self.portable.is_none()
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                let _ = observed;
                self.portable.is_none()
            }
        };
        if needs {
            let (layout, group) = self.create_layouts(device, false, observed);
            let built = PortableBindings {
                layout,
                sets: vec![CachedGroup::new(group)],
            };
            #[cfg(feature = "diagnostics")]
            if observed {
                self.observation.as_mut().unwrap().portable = Some(built);
            } else {
                self.portable = Some(built);
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                self.portable = Some(built);
            }
        }
        #[cfg(feature = "diagnostics")]
        if observed {
            return self
                .observation
                .as_mut()
                .unwrap()
                .portable
                .as_mut()
                .unwrap();
        }
        self.portable.as_mut().unwrap()
    }

    fn hardware_bindings(
        &mut self,
        device: &wgpu::Device,
        observed: bool,
    ) -> &mut HardwareBindings {
        let needs = {
            #[cfg(feature = "diagnostics")]
            {
                if observed {
                    self.observation.as_ref().unwrap().hardware.is_none()
                } else {
                    self.hardware.is_none()
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                let _ = observed;
                self.hardware.is_none()
            }
        };
        if needs {
            let (layout, group) = self.create_layouts(device, true, observed);
            let built = HardwareBindings {
                layout,
                groups: Arc::new(Mutex::new(TraceGroups {
                    generation: None,
                    sets: vec![CachedGroup::new(group)],
                })),
            };
            #[cfg(feature = "diagnostics")]
            if observed {
                self.observation.as_mut().unwrap().hardware = Some(built);
            } else {
                self.hardware = Some(built);
            }
            #[cfg(not(feature = "diagnostics"))]
            {
                self.hardware = Some(built);
            }
        }
        #[cfg(feature = "diagnostics")]
        if observed {
            return self
                .observation
                .as_mut()
                .unwrap()
                .hardware
                .as_mut()
                .unwrap();
        }
        self.hardware.as_mut().unwrap()
    }

    fn pipeline_layout(
        &mut self,
        device: &wgpu::Device,
        hardware: bool,
        observed: bool,
    ) -> wgpu::PipelineLayout {
        if hardware {
            self.hardware_bindings(device, observed).layout.clone()
        } else {
            self.portable_bindings(device, observed).layout.clone()
        }
    }

    fn program(
        &mut self,
        device: &wgpu::Device,
        program: Option<HardwareProgram>,
    ) -> (SharedModule, wgpu::PipelineLayout) {
        let layout = self.pipeline_layout(device, program.is_some(), false);
        let shader = self.shaders.entry(program).or_insert_with(|| {
            let root = self.root;
            let arrays =
                shading::bind::ray_maps::capacity(device.features(), &device.limits()) != 0;
            SharedModule::new(self.label, move || {
                let trace =
                    program.map_or_else(|| shading::ray_trace_root(None), HardwareProgram::root);
                shading::compose_trace(&[root, trace], arrays)
            })
        });
        (shader.clone(), layout)
    }

    /// The path the frame's rays take on `hardware`, whose pipeline for
    /// `key` `pipelines` then holds, or none in a planning pass while it is
    /// missing: `create` makes it from the path's module and layout, where
    /// first needed or in a compile job named `label`. The candidate
    /// form's program and pipeline are made inside error scopes; a compile,
    /// validation or internal error falls the device back to the baseline
    /// form for good, which `hardware`'s form then names, and the
    /// baseline's pipeline is made instead. A failure is one naga's or the
    /// driver's compiler (Metal's shader compiler, Vulkan's driver, DX12's
    /// DXC) raises; a wrong result or a driver fault is no failure.
    pub fn pipeline<K: Copy + Eq + Hash, P: WasmNotSend + 'static>(
        &mut self,
        (device, compiler): (&wgpu::Device, &Compiler),
        hardware: Option<HardwareRays<'_>>,
        (pipelines, key): (&mut TracePipelines<K, P>, K),
        label: &'static str,
        create: impl Fn(&Creator<'_>, &wgpu::ShaderModule, &wgpu::PipelineLayout, bool) -> Creation<P>
        + Clone
        + WasmNotSend
        + 'static,
    ) -> Option<TraceProgram> {
        let program = hardware.map(HardwareProgram::of);
        let plain = TraceProgram {
            hardware: program,
            observed: false,
        };
        if let Some(rays) = hardware
            && program.is_some_and(HardwareProgram::candidates)
        {
            let ready = pipelines
                .entry((key, plain))
                .or_default()
                .get(compiler, label, || {
                    let (shader, layout) = self.program(device, program);
                    let (create, failure) = (create.clone(), rays.device_form.failure.clone());
                    // Created at once, inside error scopes of its own: the
                    // candidate form needs hardware rays, which no browser
                    // has, so it is native's and synchronous.
                    move |creator: &Creator<'_>| {
                        let device = creator.device();
                        let (pipeline, error) = scoped(device, || {
                            create(&Creator::now(device), shader.get(device), &layout, false).now()
                        });
                        if let Some(error) = error {
                            let _ = failure.set(format!(
                                "a tracing program of the candidate form failed on this device, \
                                 so rays trace in the baseline form: {error}"
                            ));
                        }
                        Creation::Ready(pipeline)
                    }
                })
                .is_some();
            if !ready {
                return None;
            }
        }
        // A job can fail before this stage next asks for a pipeline.
        // Neither candidate program can run again on this device.
        if hardware.is_some_and(|rays| rays.device_form.failure().is_some())
            && self
                .shaders
                .keys()
                .any(|p| p.is_some_and(HardwareProgram::candidates))
        {
            self.shaders
                .retain(|p, _| !p.is_some_and(HardwareProgram::candidates));
            pipelines.retain(|(_, p), _| !p.hardware.is_some_and(HardwareProgram::candidates));
        }
        let program = hardware.map(HardwareProgram::of);
        let plain = TraceProgram {
            hardware: program,
            observed: false,
        };
        // Always warm the ordinary path. A saturated queue must be able
        // to skip observation without compiling anything during rendering.
        pipelines
            .entry((key, plain))
            .or_default()
            .get(compiler, label, || {
                let (shader, layout) = self.program(device, program);
                let create = create.clone();
                move |creator: &Creator<'_>| {
                    create(creator, shader.get(creator.device()), &layout, false)
                }
            })?;
        #[cfg(feature = "diagnostics")]
        if self.observation.as_ref().is_some_and(|obs| obs.active) {
            // Instrument the selected program only. Diagnostics cannot
            // select a different traversal or trigger candidate fallback.
            let observed = TraceProgram {
                hardware: program,
                observed: true,
            };
            pipelines
                .entry((key, observed))
                .or_default()
                .get(compiler, label, || {
                    let layout = self.pipeline_layout(device, program.is_some(), true);
                    let shader = self.shaders[&program].clone();
                    move |creator: &Creator<'_>| {
                        create(creator, shader.get(creator.device()), &layout, true)
                    }
                })?;
            return Some(observed);
        }
        Some(plain)
    }

    /// Group 3 of the path `hardware` takes, binding `entries` and, on the
    /// hardware path, its TLAS, kept while the TLAS and the entries are.
    pub fn group(
        &mut self,
        device: &wgpu::Device,
        hardware: Option<HardwareRays<'_>>,
        entries: &[(u32, wgpu::BindingResource<'_>)],
    ) -> wgpu::BindGroup {
        self.group_at(device, hardware, 0, entries)
    }

    /// `group`, for a stage that binds several sets of entries in a frame:
    /// the group of its set `set`, each kept apart from the others'.
    pub fn group_at(
        &mut self,
        device: &wgpu::Device,
        hardware: Option<HardwareRays<'_>>,
        set: usize,
        entries: &[(u32, wgpu::BindingResource<'_>)],
    ) -> wgpu::BindGroup {
        let label = self.label;
        #[cfg(feature = "diagnostics")]
        let costs = self
            .observation
            .as_ref()
            .filter(|obs| obs.active)
            .map(|obs| obs.costs[set].view.clone());
        #[cfg(feature = "diagnostics")]
        let observed = costs.is_some();
        #[cfg(not(feature = "diagnostics"))]
        let observed = false;
        let entries = entries.iter().cloned();
        #[cfg(feature = "diagnostics")]
        let entries = entries.chain(costs.as_ref().map(|view| {
            (
                super::ray_observation::BINDING,
                wgpu::BindingResource::TextureView(view),
            )
        }));
        if let Some(rays) = hardware {
            let path = self.hardware_bindings(device, observed);
            let mut cache = path.groups.lock().unwrap();
            if cache.generation != Some(rays.tlas.generation) {
                cache.sets.iter_mut().for_each(CachedGroup::forget);
                cache.generation = Some(rays.tlas.generation);
                let weak = Arc::downgrade(&path.groups);
                rays.tlas.track(weak);
            }
            while cache.sets.len() <= set {
                let sibling = cache.sets[0].sibling();
                cache.sets.push(sibling);
            }
            cache.sets[set]
                .get_from(
                    device,
                    label,
                    entries.chain(std::iter::once((
                        shading::bind::hardware::SCENE_TLAS,
                        rays.tlas.raw.as_binding(),
                    ))),
                    Some(rays.tlas.generation),
                )
                .clone()
        } else {
            let path = self.portable_bindings(device, observed);
            while path.sets.len() <= set {
                let sibling = path.sets[0].sibling();
                path.sets.push(sibling);
            }
            path.sets[set]
                .get_from(device, label, entries, None)
                .clone()
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl TracePaths {
    /// The groups its paths keep, for tests that observe their reuse.
    pub(crate) fn cached_groups(&self) -> impl Iterator<Item = wgpu::BindGroup> {
        let portable = self.portable.iter().flat_map(|path| {
            path.sets
                .iter()
                .filter_map(CachedGroup::cached)
                .cloned()
                .collect::<Vec<_>>()
        });
        let hardware = self.hardware.iter().flat_map(|path| {
            path.groups
                .lock()
                .unwrap()
                .sets
                .iter()
                .filter_map(CachedGroup::cached)
                .cloned()
                .collect::<Vec<_>>()
        });
        portable.chain(hardware)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::{DeviceRayForm, TracePaths, TracePipelines};
    use crate::content::identity::Identity;
    use crate::shading::bind::BindingTier;
    use crate::shading::{Module, RayQueryForm};
    use crate::test_support;
    use crate::view::compile::{Compiler, Creator};
    use crate::view::frame::HardwareRays;
    use crate::{AlphaMode, InstanceState, Mobility, Scene, SurfaceMaterial};
    use glam::{Mat4, Vec3};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    // Two parallel rays through the left and right halves of a card.
    // The short visibility segments end between the card and the cube.
    static TRACE: Module = Module {
        name: "trace_paths_test",
        source: r#"
@group(3) @binding(0) var<storage,read_write> results:array<vec4<u32>>;
fn shoot(i:u32) {
 // A clean miss and a single-sided exit from inside the rear cube.
 if i>=2u {
  let o=vec3(0.,select(2.,0.,i==3u),-1.9);
  let hit=scene_trace_nearest(SceneRay(vec4(o,0.),vec4(1.,0.,0.,1.)),SCENE_SIDES_AS_RASTER);
  results[i]=hit.intersection;
  return;
 }
 let o=vec3(select(-0.25,0.25,i==1u),0.,2.);
 let d=vec3(0.,0.,-1.);
 let hit=scene_trace_nearest(SceneRay(vec4(o,0.),vec4(d,10.)),SCENE_SIDES_BOTH);
 let visible=scene_segment_visible(o,d,0.,2.75,SCENE_SIDES_BOTH);
 results[i]=vec4(hit.intersection.xy,bitcast<u32>(hit.coords.x),select(0u,1u,visible));
}
@compute @workgroup_size(4) fn trace(@builtin(local_invocation_index) i:u32) {
 shoot(i);
}
@compute @workgroup_size(4) fn observed(@builtin(local_invocation_index) i:u32) {
 shoot(i);
 scene_store_costs(0u,i,0u,scene_ray_work);
}
"#,
        deps: &[
            &crate::shading::SCENE_RAYS_PREDICATE,
            &crate::shading::SCENE_RAY_COSTS,
        ],
    };

    // A stale complete-coverage pipeline loses the nearer portable card.
    // A stale opacity choice can lose the hole or spend the wrong pipeline
    // on an evicted mask. Observe actual GPU hits and compile jobs across
    // transitions, including fallback over structures built for candidates.
    #[test]
    fn tracing_programs_follow_admission_and_survive_candidate_failure() {
        let Some((device, queue)) = test_support::ray_tracing_device(|limits| wgpu::Limits {
            max_tlas_instance_count: 2,
            ..limits
        }) else {
            return;
        };
        let mut scene = Scene::new(&device, &queue);
        let mut cube = test_support::cube();
        // Only the +Z face. Neither ray hits a diagonal, so each
        // crosses exactly one candidate when the card is masked.
        cube.meshes[0].indices.drain(..30);
        for vertex in &mut cube.meshes[0].vertices {
            vertex.color[3] = vertex.position[0] + 0.5;
        }
        let (ids, front) = test_support::add_static(&device, &queue, &mut scene, cube);
        // This model alone spends the first frame's BLAS budget.
        let mut large = test_support::cube();
        large.materials[0].double_sided = false;
        let vertices = &mut large.meshes[0].vertices;
        vertices.resize(500_000, vertices[0]);
        let back_model = scene.add_asset(&device, &queue, large).unwrap().model;
        let place = |scene: &mut Scene, z| {
            scene
                .add_instance(
                    &device,
                    &queue,
                    InstanceState {
                        pose: Mat4::from_translation(Vec3::Z * z),
                        ..InstanceState::new(back_model)
                    },
                    Mobility::Static,
                )
                .unwrap()
        };
        let back = place(&mut scene, -2.);
        let edit = |scene: &mut Scene, alpha| {
            let material = ids.materials[0];
            let values = scene.material(material).unwrap();
            scene
                .set_material(&queue, material, SurfaceMaterial { alpha, ..values })
                .unwrap();
        };
        let device_form = DeviceRayForm::new(RayQueryForm::Candidates);
        let compiler = Compiler::new(&device);
        let lit = crate::shading::bind::LitLayout {
            layout: device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: None,
                entries: &[],
            }),
            tier: BindingTier::Basic,
        };
        let empty = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &lit.layout,
            entries: &[],
        });
        let output = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 64,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let entries = [wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }];
        let mut paths = TracePaths::new("trace", &TRACE, &entries, &lit, scene.scene_layout());
        let mut pipelines = TracePipelines::new();
        let fail = Arc::new(AtomicBool::new(false));
        let create = {
            let fail = fail.clone();
            move |creator: &Creator<'_>,
                  shader: &wgpu::ShaderModule,
                  layout: &wgpu::PipelineLayout,
                  observed: bool| {
                let invalid = fail.swap(false, Ordering::Relaxed);
                creator.compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: Some(layout),
                    module: shader,
                    entry_point: Some(if invalid {
                        "no_such_entry"
                    } else if observed {
                        "observed"
                    } else {
                        "trace"
                    }),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("ray_observation_enabled", f64::from(observed))],
                        ..Default::default()
                    },
                    cache: None,
                })
            }
        };
        #[cfg(feature = "diagnostics")]
        let mut reports = crate::view::ray_observation::RayFrames::default();
        let mut frame = |scene: &mut Scene, eye: Option<f32>, cut_out, new_jobs| {
            scene.begin_frame(&device, &queue);
            let mut encoder = device.create_command_encoder(&Default::default());
            if let Some(z) = eye {
                scene
                    .prepare_acceleration_structures(
                        &device,
                        &queue,
                        Vec3::Z * z,
                        device_form.form(),
                    )
                    .unwrap();
                scene.encode_acceleration_structures(&mut encoder);
            } else {
                scene.free_acceleration_structures();
            }
            scene.update_rays(&queue, u32::MAX, eye.is_some());
            let hardware = scene
                .acceleration_structures()
                .map(|a| HardwareRays::prepared(a, &device_form));
            let variant = fail.load(Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            paths.observe(false, false);
            let mut pipeline = || {
                paths.pipeline(
                    (&device, &compiler),
                    hardware,
                    (&mut pipelines, variant),
                    "trace",
                    create.clone(),
                )
            };
            let (jobs, _) = compiler.plan(|| {
                pipeline();
            });
            assert_eq!(jobs.len(), new_jobs);
            for job in jobs {
                job.run();
            }
            #[cfg(not(feature = "diagnostics"))]
            let program = pipeline().unwrap();
            #[cfg(feature = "diagnostics")]
            let program = {
                reports.begin();
                paths.observe(true, reports.ready(&compiler));
                let observed = paths
                    .pipeline(
                        (&device, &compiler),
                        hardware,
                        (&mut pipelines, variant),
                        "trace",
                        create.clone(),
                    )
                    .unwrap();
                paths.prepare_costs(&device, reports.pipeline(), 0, 1, 1);
                observed
            };
            let group = paths.group(&device, hardware, &[(0, output.as_entire_binding())]);
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipelines[&(variant, program)].ready().unwrap());
                pass.set_bind_group(0, &empty, &[]);
                pass.set_bind_group(1, &scene.scene_group, &[]);
                if let Some(maps) = scene.materials.ray_maps() {
                    pass.set_bind_group(2, maps, &[]);
                }
                pass.set_bind_group(3, &group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            #[cfg(feature = "diagnostics")]
            {
                reports.reduce(
                    &device,
                    &mut encoder,
                    paths.costs(0).unwrap(),
                    |frame| &mut frame.world,
                    |pass| pass.dispatch_workgroups(1, 1, 1),
                );
                reports.copy(&device, &mut encoder);
            }
            queue.submit([encoder.finish()]);
            #[cfg(feature = "diagnostics")]
            reports.submitted();
            scene.finish_open_frame();
            let words = test_support::read_words(&device, &queue, &output);
            assert_eq!((words[8], words[12]), (0, 0));
            for (i, hit) in words[..8].chunks_exact(4).enumerate() {
                let hole = cut_out && i == 0;
                let (instance, t) = if hole { (back, 3.5) } else { (front, 1.5) };
                assert_eq!(&hit[..2], &[1, instance.index() as u32]);
                assert!((f32::from_bits(hit[2]) - t).abs() < 1e-5);
                assert_eq!(hit[3], u32::from(hole));
            }
            #[cfg(feature = "diagnostics")]
            {
                let work = reports.take(&device)[0].world_reflections.unwrap();
                assert_eq!(work.rays, 6);
                assert_eq!((work.hardware_exhausted, work.walk_exhausted), (0, 0));
                if eye.is_none() {
                    assert_eq!((work.hardware_queries, work.portable_queries), (0, 6));
                } else if variant {
                    // Forced opacity rejects the hole once for nearest,
                    // twice for visibility (any-hit, then nearest), plus
                    // the rear cube's exit. All four restart.
                    assert_eq!(
                        (work.hardware_queries, work.rejected_hits, work.retries),
                        (10, 4, 4)
                    );
                } else {
                    assert_eq!(
                        (
                            work.hardware_queries,
                            work.rejected_hits,
                            work.retries,
                            work.most_hardware_queries
                        ),
                        (7, 1, 1, 2)
                    );
                }
                work
            }
        };

        // First the nearer card is pending. Each of the six walks
        // visits the instance leaf and the card's single triangle leaf.
        let _pending = frame(&mut scene, Some(-5.), false, 1);
        let _full = frame(&mut scene, Some(-5.), false, 1);
        edit(&mut scene, AlphaMode::Mask { cutoff: 0.5 });
        let _masked = frame(&mut scene, Some(2.), true, 1);
        #[cfg(feature = "diagnostics")]
        {
            assert_eq!(
                (
                    _pending.portable_queries,
                    _pending.visits,
                    _pending.most_visits
                ),
                (6, 12, 2)
            );
            assert_eq!(
                (_full.portable_queries, _full.visits, _full.most_visits),
                (0, 0, 0)
            );
            assert_eq!((_full.candidates, _full.confirmed), (0, 0));
            assert_eq!((_masked.candidates, _masked.confirmed), (4, 2));
        }
        let extra = place(&mut scene, -4.);
        frame(&mut scene, Some(2.), true, 1);
        // The only masked instance leaves the TLAS. Reuse the opaque
        // hybrid program from ramp-in, then the masked one on its return.
        frame(&mut scene, Some(-5.), true, 0);
        frame(&mut scene, Some(2.), true, 0);
        scene.remove_instance(extra).unwrap();
        edit(&mut scene, AlphaMode::Opaque);
        frame(&mut scene, Some(2.), false, 0);
        frame(&mut scene, None, false, 1);
        frame(&mut scene, Some(2.), false, 0);
        assert!(device_form.failure().is_none());

        // Fail a fresh variant in a compile job. The fallback must still
        // cut holes on the already built TLAS, then move that card to the
        // walk on the next frame, reusing the first hybrid pipeline.
        edit(&mut scene, AlphaMode::Mask { cutoff: 0.5 });
        fail.store(true, Ordering::Relaxed);
        frame(&mut scene, Some(2.), true, 1);
        assert!(device_form.failure().is_some());
        frame(&mut scene, Some(2.), true, 0);
        frame(&mut scene, None, true, 0);
    }
}
