//! The scene's ray queries: the WGSL modules that trace the scene, through
//! the portable walk or a query specialised to the frame's TLAS, and
//! the root a tracing pipeline composes.
use super::{
    BC7, BIND_SCENE, DEFORMATION, FINITE, MATERIAL, Module, OBJECT_OVERRIDE, PACKED_VERTEX,
    SCENE_SOURCE, SRGB,
};

/// The portable library never declares native-only binding arrays.
static RAY_MAPS: Module = Module {
    name: "scene_rays_maps",
    source: "fn scene_sample_image(image:u32,uv:vec2<f32>,state:u32,srgb:bool,size:vec2<u32>,lod:f32)->vec4<f32>{
        return scene_sample_software(image,uv,state,srgb,size,lod);
    }",
    deps: &[],
};

pub(crate) fn compose_trace(roots: &[&'static Module], arrays: bool) -> String {
    super::compose_with(roots, |module| {
        if arrays && std::ptr::eq(module, &RAY_MAPS) {
            sgl_post_fx::embed_wgsl!("scene_rays_maps.wgsl")
        } else {
            module.source
        }
    })
}

/// Group 1 supplies scene geometry and materials for ray queries.
/// Ray hits read the instance pose and flags from the object records.
pub(crate) static SCENE_RAYS: Module = Module {
    name: "scene_rays",
    source: sgl_post_fx::embed_wgsl!("scene_rays.wgsl"),
    deps: &[
        &MATERIAL,
        &SCENE_SOURCE,
        &SRGB,
        &PACKED_VERTEX,
        &BIND_SCENE,
        &BC7,
        &RAY_MAPS,
        &DEFORMATION,
        &super::samplers::SAMPLER_STATE,
    ],
};
/// The one acceptance predicate of every scene ray, the ray's validity test
/// and the side policies (`SCENE_SIDES_*`), which every trace composes, with
/// the instance material overrides it and a hit's shading read.
pub(crate) static SCENE_RAYS_PREDICATE: Module = Module {
    name: "scene_rays_predicate",
    source: sgl_post_fx::embed_wgsl!("scene_rays_predicate.wgsl"),
    deps: &[&SCENE_RAYS, &FINITE, &OBJECT_OVERRIDE],
};
/// Ray kinds, observation records and the shared entry points. Each
/// composition supplies exactly one implementation of scene_trace_valid.
static SCENE_RAYS_TRACE: Module = Module {
    name: "scene_rays_trace",
    source: sgl_post_fx::embed_wgsl!("scene_rays_trace.wgsl"),
    deps: &[&SCENE_RAYS_PREDICATE],
};
pub(crate) static SCENE_RAY_COSTS: Module = Module {
    name: "scene_ray_costs",
    source: sgl_post_fx::embed_wgsl!("scene_rays_costs.wgsl"),
    deps: &[],
};
#[cfg(feature = "diagnostics")]
pub(crate) static SCENE_RAY_REDUCE: Module = Module {
    name: "scene_ray_reduce",
    source: sgl_post_fx::embed_wgsl!("scene_rays_reduce.wgsl"),
    deps: &[],
};
#[cfg(feature = "diagnostics")]
pub(crate) static SCREEN_RAY_REDUCE: Module = Module {
    name: "ray_reduction",
    source: "@compute @workgroup_size(1)
fn reduce_rays(@builtin(workgroup_id) group:vec3<u32>,@builtin(num_workgroups) grid:vec3<u32>) {
 scene_sum_costs(group.y*grid.x+group.x,0u);
}",
    deps: &[&SCENE_RAY_REDUCE],
};

static SCENE_RAYS_WALK: Module = Module {
    name: "scene_rays_walk",
    source: sgl_post_fx::embed_wgsl!("scene_rays_walk.wgsl"),
    deps: &[&SCENE_RAYS_TRACE],
};
pub(crate) static SCENE_RAYS_PORTABLE: Module = Module {
    name: "scene_rays_portable",
    source: sgl_post_fx::embed_wgsl!("scene_rays_portable.wgsl"),
    deps: &[&SCENE_RAYS_WALK],
};
/// Both query modules provide scene_hardware_query to this shared traversal.
static SCENE_RAYS_HARDWARE: Module = Module {
    name: "scene_rays_hardware",
    source: sgl_post_fx::embed_wgsl!("scene_rays_hardware.wgsl"),
    deps: &[&SCENE_RAYS_PREDICATE],
};
static SCENE_RAYS_QUERY_OPAQUE: Module = Module {
    name: "scene_rays_query_opaque",
    source: sgl_post_fx::embed_wgsl!("scene_rays_query_opaque.wgsl"),
    deps: &[&SCENE_RAYS_HARDWARE],
};
static SCENE_RAYS_QUERY_CANDIDATES: Module = Module {
    name: "scene_rays_query_candidates",
    source: sgl_post_fx::embed_wgsl!("scene_rays_query_candidates.wgsl"),
    deps: &[&SCENE_RAYS_HARDWARE],
};

/// Which geometry the device admits and how it builds its BLASes. A
/// candidate device can use either query on an opaque TLAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RayQueryForm {
    /// Every BLAS geometry opaque, one query per look and a re-trace past
    /// a committed hit the shared predicate rejects; masked models'
    /// instances are traced by the portable walk.
    Baseline,
    /// A masked mesh's geometry not opaque, its instances in the TLAS, and
    /// a candidate loop that runs the shared predicate on each of its
    /// triangles a ray crosses, confirming those it accepts.
    Candidates,
}

/// The form Vulkan and DX12 run (`RayQueryForm::of_backend`): the baseline
/// until the candidate form's benefit is measured on their hardware (RD-6),
/// a recorded decision and never a setting (AR-3). The candidate form has
/// not run on Vulkan or DX12 hardware yet (#23): the owner has none that
/// traces rays, and MoltenVK offers no ray query.
pub(crate) const LOWERED_FORM: RayQueryForm = RayQueryForm::Baseline;

/// The form Metal runs (`RayQueryForm::of_backend`): the candidate form, a
/// recorded decision and never a setting (AR-3), the owner's choice on
/// these measurements on an Apple M5 (#211; release builds, median GPU ms
/// of the passes that trace, candidates against the baseline). Where
/// masked content is traced, the candidate loop replaces the portable
/// walk, or a deforming instance's re-traces: among 266 static hedges of
/// cut-out cards at 1920×1080 the frame took 19.2 against 22.6 (dynamic
/// GI rays 0.31 against 0.79, ray-traced shadow rays 1.11 against 2.15,
/// world reflection rays 3.37 against 5.23), and among a crowd's masked
/// hair cards at 960×540 dynamic GI rays took 0.25 against 0.36. The
/// larger candidate program cost 14% on opaque shadow rays (1.00 vs
/// 0.88 ms). Keep candidate BLAS construction but specialise the program
/// per frame (#1117). On M5 Metal at 1080p, release, 120 timed frames,
/// reconstructed 1,000-prop / nine-light scene: with complete coverage
/// shadow rays fell from 4.11 to 2.92 ms, with one residual instance
/// from 6.50 to 6.17. On 266 masked hedges, omitting the empty walk
/// cut GI rays from 1.19 to 1.00 ms. Keep the hybrid candidate path
/// for masked TLASes with residual instances.
pub(crate) const METAL_FORM: RayQueryForm = RayQueryForm::Candidates;

impl RayQueryForm {
    /// Whether `backend` may run a candidate loop: Vulkan, DX12 and Metal,
    /// whose naga 30 SPIR-V, HLSL and MSL writers lower it (the MSL writer
    /// through Metal's `intersection_query`, `back/msl/ray.rs` 363–495,
    /// validated on an Apple M5 by #211). No other backend has ray queries.
    pub fn lowered(backend: wgpu::Backend) -> bool {
        matches!(
            backend,
            wgpu::Backend::Vulkan | wgpu::Backend::Dx12 | wgpu::Backend::Metal
        )
    }

    /// The form a device of `backend` runs: the form recorded for it
    /// (`METAL_FORM`, else `LOWERED_FORM`) where it may run the candidate
    /// form, else the baseline.
    pub fn of_backend(backend: wgpu::Backend) -> Self {
        let recorded = match backend {
            wgpu::Backend::Metal => METAL_FORM,
            _ => LOWERED_FORM,
        };
        Self::gated(backend, recorded)
    }

    /// `form` where `backend` may run the candidate form, else the
    /// baseline.
    fn gated(backend: wgpu::Backend, form: Self) -> Self {
        if Self::lowered(backend) {
            form
        } else {
            Self::Baseline
        }
    }

    /// Complete coverage. No dependency on the portable traversal.
    pub fn tlas_root(self) -> &'static Module {
        const TLAS: &str = sgl_post_fx::embed_wgsl!("scene_rays_tlas.wgsl");
        static OPAQUE: Module = Module {
            name: "scene_rays_tlas_opaque",
            source: TLAS,
            deps: &[&SCENE_RAYS_TRACE, &SCENE_RAYS_QUERY_OPAQUE],
        };
        static CANDIDATES: Module = Module {
            name: "scene_rays_tlas_candidates",
            source: TLAS,
            deps: &[&SCENE_RAYS_TRACE, &SCENE_RAYS_QUERY_CANDIDATES],
        };
        match self {
            Self::Baseline => &OPAQUE,
            Self::Candidates => &CANDIDATES,
        }
    }
}

/// A program that must walk the portable BVHs, alone or alongside a TLAS.
pub(crate) fn ray_trace_root(form: Option<RayQueryForm>) -> &'static Module {
    const HYBRID: &str = sgl_post_fx::embed_wgsl!("scene_rays_hybrid.wgsl");
    static OPAQUE: Module = Module {
        name: "scene_rays_hybrid_opaque",
        source: HYBRID,
        deps: &[&SCENE_RAYS_WALK, &SCENE_RAYS_QUERY_OPAQUE],
    };
    static CANDIDATES: Module = Module {
        name: "scene_rays_hybrid_candidates",
        source: HYBRID,
        deps: &[&SCENE_RAYS_WALK, &SCENE_RAYS_QUERY_CANDIDATES],
    };
    match form {
        None => &SCENE_RAYS_PORTABLE,
        Some(RayQueryForm::Baseline) => &OPAQUE,
        Some(RayQueryForm::Candidates) => &CANDIDATES,
    }
}

#[cfg(test)]
mod form_tests {
    use super::RayQueryForm;
    use wasm_bindgen_test::wasm_bindgen_test;

    // Plausible defects: a backend given another backend's recorded form
    // (the match in `of_backend` wrong), or a backend whose shader writer
    // cannot lower the candidate loop given the candidate form once a
    // recorded choice becomes it (the gate bypassed or dropped). The oracle
    // is what the architecture records: Metal runs the candidate form
    // (#211), Vulkan and DX12 the baseline until it is measured there, and
    // no other backend has ray queries.
    #[wasm_bindgen_test(unsupported = test)]
    fn each_backend_runs_its_recorded_form() {
        use RayQueryForm::{Baseline, Candidates};
        use wgpu::Backend::{BrowserWebGpu, Dx12, Gl, Metal, Noop, Vulkan};
        for (backend, form) in [
            (Vulkan, Baseline),
            (Dx12, Baseline),
            (Metal, Candidates),
            (Gl, Baseline),
            (BrowserWebGpu, Baseline),
            (Noop, Baseline),
        ] {
            assert_eq!(RayQueryForm::of_backend(backend), form, "{backend:?}");
        }
        for backend in [Gl, BrowserWebGpu, Noop] {
            assert_eq!(
                RayQueryForm::gated(backend, Candidates),
                Baseline,
                "{backend:?}"
            );
        }
    }
}
