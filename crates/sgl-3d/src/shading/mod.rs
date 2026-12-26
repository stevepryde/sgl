//! The shared WGSL library: named modules with declared dependencies, composed
//! into programs by one function, and the Rust layouts that mirror them.
//!
//! A library module references the bindings it reads by name (`view`,
//! `frame`, `environment_map`, ...); the program chooses the bind module that
//! declares them (`BIND_LIT`, `BIND_UNLIT`, `BIND_SHADOW`).
//! Every struct, binding and function is declared by exactly one module.
#[cfg(all(test, not(target_arch = "wasm32")))]
mod anisotropy_tests;
pub(crate) mod bind;
pub(crate) mod caustics;
pub(crate) mod clusters;
pub(crate) mod culling;
pub(crate) mod decals;
pub(crate) mod deformation;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod diffuse_transmission_tests;
pub(crate) mod dynamic_gi;
pub(crate) mod fog;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod fog_plane_tests;
pub(crate) mod gbuffer;
pub(crate) mod glow;
pub(crate) mod hdr_effect;
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) mod iridescence_tests;
#[cfg(test)]
pub(crate) mod layout_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod light_cookie_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod light_reach_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod lighting_model_tests;
pub(crate) mod lights;
pub(crate) mod lod;
pub(crate) mod material;
pub(crate) mod material_outline;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod micro_shadow_tests;
pub(crate) mod motion_tiles;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod occlusion_tests;
pub(crate) mod particles;
pub(crate) mod planar_coverage;
pub(crate) mod pmrem_filter;
pub(crate) mod tiers;
pub(crate) use tiers::{material_provider, occlusion_specular_provider, transmission_provider};
// Wired into the ray source and its readers with #135's prepared models.
pub(crate) mod map_uvs;
pub(crate) mod packed_vertex;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod packed_vertex_tests;
pub(crate) mod programs;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod rect_light_tests;
pub(crate) mod samplers;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod scene_ray_valid_tests;
mod scene_rays;
pub(crate) use scene_rays::SCENE_RAY_COSTS;
#[cfg(feature = "diagnostics")]
pub(crate) use scene_rays::SCREEN_RAY_REDUCE;
pub(crate) mod shader;
pub(crate) mod sky;
pub(crate) mod sky_layer;
#[cfg(test)]
pub(crate) use scene_rays::SCENE_RAYS_PORTABLE;
pub(crate) use scene_rays::{
    RayQueryForm, SCENE_RAYS, SCENE_RAYS_PREDICATE, compose_trace, ray_trace_root,
};
pub(crate) mod shadow_mask;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod shadow_normal_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod sheen_tests;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod specular_aa_tests;
pub(crate) mod sprite;
pub(crate) mod srgb;
mod surface_modules;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod view_depth_tests;
pub(crate) use surface_modules::{
    LOOKUP_TABLES, MATERIAL_SURFACE_RASTER, OCCLUSION, SPECULAR_LOBES, SURFACE, SURFACE_RASTER,
    SURFACE_RAY, TRANSMISSION,
};
pub(crate) mod uniforms;
pub(crate) mod vertex;
pub(crate) mod water_style;
pub(crate) use water_style::WATER_STYLE;

/// One WGSL source file and the modules it uses.
pub(crate) struct Module {
    pub name: &'static str,
    pub source: &'static str,
    pub deps: &'static [&'static Module],
}

/// Default FP32 low-precision alias module. Programs that specialize bounded
/// workgroup storage or local arithmetic for `SHADER_F16` depend on this
/// module; [`compose_precision`] swaps it for `enable f16; alias lpfloat = f16;`
/// when the device enables `SHADER_F16`.
pub(crate) static PRECISION_F32: Module = Module {
    name: "precision_f32",
    source: "alias lpfloat = f32;\n",
    deps: &[],
};

/// Composes `roots`, specializing [`PRECISION_F32`] to `f16` when `f16` is
/// true (`device.features().contains(wgpu::Features::SHADER_F16)`).
pub(crate) fn compose_precision(roots: &[&'static Module], f16: bool) -> String {
    if !f16 {
        return compose(roots);
    }
    compose_with(roots, |module| {
        if std::ptr::eq(module, &PRECISION_F32) {
            "enable f16;\nalias lpfloat = f16;\n"
        } else {
            module.source
        }
    })
}

/// The dependency-first concatenation of `roots` and everything they use,
/// each module once, with every `enable` directive a module declares
/// hoisted to the program's head, once, where naga alone accepts it.
pub(crate) fn compose(roots: &[&'static Module]) -> String {
    compose_with(roots, |module| module.source)
}

pub(crate) static WATER_OPTICS: Module = Module {
    name: "water_optics",
    source: sgl_post_fx::embed_wgsl!("water_optics.wgsl"),
    deps: &[&UNIFORMS, &PBR, &SCENE_COLOR],
};

/// Only transparent pipelines over a resolved basin bind the ray interval.
pub(crate) fn compose_transparent(roots: &[&'static Module], water: bool) -> String {
    if !water {
        return compose(roots);
    }
    let mut all = roots.to_vec();
    all.push(&WATER_OPTICS);
    compose_with(&all, |module| {
        if std::ptr::eq(module, &FRAME_FOG) {
            sgl_post_fx::embed_wgsl!("water_fog.wgsl")
        } else {
            module.source
        }
    })
}

fn compose_with(roots: &[&'static Module], source: impl Fn(&Module) -> &'static str) -> String {
    fn visit(module: &'static Module, ordered: &mut Vec<&'static Module>) {
        if let Some(seen) = ordered.iter().find(|seen| seen.name == module.name) {
            debug_assert!(
                std::ptr::eq(*seen, module),
                "two WGSL modules are named {}",
                module.name
            );
            return;
        }
        for dependency in module.deps {
            visit(dependency, ordered);
        }
        ordered.push(module);
    }
    let mut ordered = Vec::new();
    for root in roots {
        visit(root, &mut ordered);
    }
    let is_directive = |line: &&str| line.trim_start().starts_with("enable ");
    let mut program = String::new();
    for module in &ordered {
        for directive in source(module).lines().filter(is_directive) {
            if !program.lines().any(|line| line == directive) {
                program.push_str(directive);
                program.push('\n');
            }
        }
    }
    for module in ordered {
        program.push_str("\n// ---- module ");
        program.push_str(module.name);
        program.push('\n');
        for line in source(module).lines().filter(|line| !is_directive(line)) {
            program.push_str(line);
            program.push('\n');
        }
    }
    program
}

/// The view's first active directional light (`PrimarySun`), shared by `Frame`
/// and `HdrEffectFrame`.
pub(crate) static PRIMARY_SUN: Module = Module {
    name: "primary_sun",
    source: sgl_post_fx::embed_wgsl!("primary_sun.wgsl"),
    deps: &[],
};
pub(crate) static UNIFORMS: Module = Module {
    name: "uniforms",
    source: sgl_post_fx::embed_wgsl!("uniforms.wgsl"),
    deps: &[&FOG, &DYNAMIC_GI, &VIEW_DEPTH, &PRIMARY_SUN],
};
pub(crate) static BIND_LIT: Module = Module {
    name: "bind_lit",
    source: sgl_post_fx::embed_wgsl!("bind_lit.wgsl"),
    deps: &[
        &UNIFORMS,
        &PROBE_SAMPLING,
        &LIGHT_RECORDS,
        &CLUSTERS,
        &DECAL_RECORDS,
    ],
};
pub(crate) static BIND_UNLIT: Module = Module {
    name: "bind_unlit",
    source: sgl_post_fx::embed_wgsl!("bind_unlit.wgsl"),
    deps: &[&UNIFORMS],
};
pub(crate) static BIND_SHADOW: Module = Module {
    name: "bind_shadow",
    source: sgl_post_fx::embed_wgsl!("bind_shadow.wgsl"),
    deps: &[&UNIFORMS],
};
pub(crate) static BIND_SCENE: Module = Module {
    name: "bind_scene",
    source: sgl_post_fx::embed_wgsl!("bind_scene.wgsl"),
    deps: &[&UNIFORMS, &DRAW_INSTANCE],
};
/// An instance's material override as its object record holds it, for every
/// reader of a material's base colour, coverage and emission, raster and ray.
/// Reads the object records.
pub(crate) static OBJECT_OVERRIDE: Module = Module {
    name: "object_override",
    source: sgl_post_fx::embed_wgsl!("object_override.wgsl"),
    deps: &[&BIND_SCENE],
};
/// One instance of a scene geometry draw, which geometry passes step
/// through and the cull stage writes.
pub(crate) static DRAW_INSTANCE: Module = Module {
    name: "draw_instance",
    source: sgl_post_fx::embed_wgsl!("draw_instance.wgsl"),
    deps: &[],
};
/// The projected error bound of a mesh's alternative.
pub(crate) static LOD: Module = Module {
    name: "lod",
    source: sgl_post_fx::embed_wgsl!("lod.wgsl"),
    deps: &[],
};
/// The cull workgroup also fixes the number of records in a full scatter chunk.
static CULL_WIDTH: Module = Module {
    name: "cull_width",
    source: "const CULL_WORKGROUP:u32=64u;\n",
    deps: &[],
};
/// The GPU draw lists' layouts, caps and clip volume test. Reads
/// `cull_view`.
pub(crate) static CULLING: Module = Module {
    name: "culling",
    source: sgl_post_fx::embed_wgsl!("culling.wgsl"),
    deps: &[&LOD, &FINITE, &CULL_WIDTH],
};
pub(crate) static BIND_MATERIAL: Module = Module {
    name: "bind_material",
    source: sgl_post_fx::embed_wgsl!("bind_material.wgsl"),
    deps: &[&MATERIAL],
};
/// The GPU-built depth-only passes' group 3: a positions slab.
pub(crate) static BIND_CASTER_POSITIONS: Module = Module {
    name: "bind_caster_positions",
    source: sgl_post_fx::embed_wgsl!("bind_caster_positions.wgsl"),
    deps: &[],
};
/// Position pulling for GPU-built depth-only passes (directional shadow
/// cascades and opaque depth prepass): 12-byte positions from group 3,
/// falling back to `scene_pulled_position` for deforming instances and meshes
/// without slab positions.
pub(crate) static PULLED_CASTER_POSITION: Module = Module {
    name: "pulled_caster_position",
    source: sgl_post_fx::embed_wgsl!("pulled_caster_position.wgsl"),
    deps: &[&BIND_CASTER_POSITIONS, &VERTEX_PULL],
};
/// The blended pipelines' group 3: the screen-space method's result, the
/// surface depth and the method's cutoff and fade.
pub(crate) static BIND_BLENDED: Module = Module {
    name: "bind_blended",
    source: sgl_post_fx::embed_wgsl!("bind_blended.wgsl"),
    deps: &[],
};
/// A material's values and flags, and which texels it cuts out.
pub(crate) static MATERIAL: Module = Module {
    name: "material",
    source: sgl_post_fx::embed_wgsl!("material.wgsl"),
    deps: &[&map_uvs::MAP_UV],
};
/// A rasterized texel of the bound material. Reads `view` and the material.
pub(crate) static MATERIAL_RASTER: Module = Module {
    name: "material_raster",
    source: sgl_post_fx::embed_wgsl!("material_raster.wgsl"),
    deps: &[
        &BIND_MATERIAL,
        &samplers::MATERIAL_SAMPLING,
        &shader::SHADER_TYPES,
    ],
};
/// Rec. 709 luminance of linear RGB, for SGL3D's own shaders; ports keep
/// their upstream helpers.
pub(crate) static LUMINANCE: Module = Module {
    name: "luminance",
    source: sgl_post_fx::embed_wgsl!("luminance.wgsl"),
    deps: &[],
};
/// The planar coverage mask's lookup (`planar_coverage`): the place of the
/// planar reflector whose surface is the surface at a pixel.
pub(crate) static PLANAR_COVERAGE: Module = Module {
    name: "planar_coverage",
    source: sgl_post_fx::embed_wgsl!("planar_coverage.wgsl"),
    deps: &[],
};
/// The bound the passes after composition read the scene colour within, and
/// composition the lit colour and ambient light (`scene_color.wgsl`).
pub(crate) static SCENE_COLOR: Module = Module {
    name: "scene_color",
    source: sgl_post_fx::embed_wgsl!("scene_color.wgsl"),
    deps: &[],
};
/// Whether a value is neither infinite nor NaN (`finite.wgsl`).
pub(crate) static FINITE: Module = Module {
    name: "finite",
    source: sgl_post_fx::embed_wgsl!("finite.wgsl"),
    deps: &[],
};
/// A linear sampler's filtered read of the scene colour within
/// `SCENE_COLOR`'s bound (`scene_color_filter.wgsl`), which post and depth
/// of field read through.
pub(crate) static SCENE_COLOR_FILTER: Module = Module {
    name: "scene_color_filter",
    source: sgl_post_fx::embed_wgsl!("scene_color_filter.wgsl"),
    deps: &[&SCENE_COLOR, &FINITE],
};
pub(crate) static WATER_PARAMS: Module = Module {
    name: "water_projection",
    source: sgl_post_fx::embed_wgsl!("caustics_params.wgsl"),
    deps: &[],
};
static WATER_LOOKUP: Module = Module {
    name: "water_lookup",
    source: sgl_post_fx::embed_wgsl!("caustics.wgsl"),
    deps: &[&WATER_PARAMS, &BIND_LIT],
};
static WATER_RADIANCE: Module = Module {
    name: "water_radiance",
    source: "fn water_radiance(index:u32,position:vec3f,radiance:vec3f)->vec3f {return radiance;}",
    deps: &[],
};
pub(crate) static PBR: Module = Module {
    name: "pbr",
    source: sgl_post_fx::embed_wgsl!("pbr.wgsl"),
    deps: &[],
};
/// sRGB encoding and decoding (`shading::srgb`).
pub(crate) static SRGB: Module = Module {
    name: "srgb",
    source: sgl_post_fx::embed_wgsl!("srgb.wgsl"),
    deps: &[],
};
/// The scene's packed vertex: its words and their decoding
/// (`shading::packed_vertex`).
pub(crate) static PACKED_VERTEX: Module = Module {
    name: "packed_vertex",
    source: sgl_post_fx::embed_wgsl!("packed_vertex.wgsl"),
    deps: &[&SRGB],
};
pub(crate) static PROBE_SAMPLING: Module = Module {
    name: "probe_sampling",
    source: sgl_post_fx::embed_wgsl!("probe_sampling.wgsl"),
    deps: &[],
};
/// A baked specular probe's mips and the roughness each holds.
pub(crate) static SPECULAR_PROBE_LEVELS: Module = Module {
    name: "specular_probe_levels",
    source: sgl_post_fx::embed_wgsl!("specular_probe_levels.wgsl"),
    deps: &[],
};
/// Reads `collection` and `baked`.
pub(crate) static PROBE_COLLECTION: Module = Module {
    name: "probe_collection",
    source: sgl_post_fx::embed_wgsl!("probe_collection.wgsl"),
    deps: &[&PROBE_SAMPLING, &SPECULAR_PROBE_LEVELS],
};
/// Reads `collection` and `baked`.
pub(crate) static PROBE_GRID: Module = Module {
    name: "probe_grid",
    source: sgl_post_fx::embed_wgsl!("probe_grid.wgsl"),
    deps: &[&PROBE_COLLECTION],
};
/// Reads `frame`, `environment_map` and `environment_sampler`.
pub(crate) static ENVIRONMENT: Module = Module {
    name: "environment",
    source: sgl_post_fx::embed_wgsl!("environment.wgsl"),
    deps: &[&PROBE_SAMPLING, &PBR],
};
pub(crate) static DYNAMIC_GI: Module = Module {
    name: "dynamic_gi",
    source: sgl_post_fx::embed_wgsl!("dynamic_gi.wgsl"),
    deps: &[],
};
/// A volume's share of a receiver by where it lies on its lattice, and the
/// light the voxel field gives the receiver.
pub(crate) static VOLUME_SHARE: Module = Module {
    name: "volume_share",
    source: sgl_post_fx::embed_wgsl!("volume_share.wgsl"),
    deps: &[],
};
/// Shared live light field for inline and deferred lighting.
pub(crate) static LIGHT_GRID: Module = Module {
    name: "light_grid",
    source: sgl_post_fx::embed_wgsl!("light_grid.wgsl"),
    deps: &[&VOLUME_SHARE, &ENVIRONMENT],
};
/// The dynamic GI cascades' irradiance at a receiver. Reads `frame`,
/// `dynamic_gi_atlas` and `linear_sampler`.
pub(crate) static DYNAMIC_GI_SAMPLE: Module = Module {
    name: "dynamic_gi_receiver",
    source: sgl_post_fx::embed_wgsl!("dynamic_gi_receiver.wgsl"),
    deps: &[&VOXEL_CONES, &VOLUME_SHARE, &ENVIRONMENT],
};
pub(crate) static VOXEL_CONES: Module = Module {
    name: "dynamic_gi_sample",
    source: sgl_post_fx::embed_wgsl!("dynamic_gi_sample.wgsl"),
    deps: &[&DYNAMIC_GI, &VOLUME_SHARE],
};
/// The volumetric fog's froxel volume: its slices, where a point samples it
/// and how it fogs a colour.
pub(crate) static FOG: Module = Module {
    name: "fog",
    source: sgl_post_fx::embed_wgsl!("fog.wgsl"),
    deps: &[],
};
/// The frame's fog over a draw's colour. Reads `view`, `frame`,
/// `fog_volume` and `fog_sampler`.
pub(crate) static FRAME_FOG: Module = Module {
    name: "frame_fog",
    source: sgl_post_fx::embed_wgsl!("frame_fog.wgsl"),
    deps: &[&UNIFORMS, &FOG],
};
/// The temporal masks' reactive value, which every draw that writes the
/// reactive mask outputs (`view::targets::mask_targets`).
pub(crate) static TEMPORAL_MASKS: Module = Module {
    name: "temporal_masks",
    source: sgl_post_fx::embed_wgsl!("temporal_masks.wgsl"),
    deps: &[],
};
/// Linear view depth under `perspective`'s projection.
pub(crate) static DEPTH: Module = Module {
    name: "depth",
    source: sgl_post_fx::embed_wgsl!("depth.wgsl"),
    deps: &[],
};
/// The view depth of a device depth under any projection, a planar
/// reflector's reflected view's clipped one among them, and
/// `SCENE_DEPTH_FAR`: the one owner of both, which the material shader and
/// HDR effect contracts, the glow and the transmission providers read.
pub(crate) static VIEW_DEPTH: Module = Module {
    name: "view_depth",
    source: sgl_post_fx::embed_wgsl!("view_depth.wgsl"),
    deps: &[],
};
/// Pseudo-random numbers from a pixel and a frame, where Wicked reads blue
/// noise: its hash33.
pub(crate) static HASH: Module = Module {
    name: "hash",
    source: sgl_post_fx::embed_wgsl!("hash.wgsl"),
    deps: &[],
};
/// Where a ray toward a light ends on it: a point of a point or spot light's
/// sphere, of a rectangle's face, or a direction within a directional
/// light's disc. Reads nothing.
pub(crate) static LIGHT_SURFACE: Module = Module {
    name: "light_surface",
    source: sgl_post_fx::embed_wgsl!("light_surface.wgsl"),
    deps: &[&LIGHT_RECORDS],
};
/// Interleaved gradient noise.
pub(crate) static NOISE: Module = Module {
    name: "noise",
    source: sgl_post_fx::embed_wgsl!("noise.wgsl"),
    deps: &[],
};
/// The shadow-map filters and receiver bias every 2D shadow kind shares.
/// Reads `frame`.
pub(crate) static SHADOW_SAMPLING: Module = Module {
    name: "shadow_sampling",
    source: sgl_post_fx::embed_wgsl!("shadow_sampling.wgsl"),
    deps: &[&NOISE],
};
/// The directional shadow's cascades. Reads `view`, `frame`,
/// `directional_shadow_map` and `shadow_sampler`, and calls the program's
/// mask and contact providers (`camera_shadow_mask`,
/// `camera_contact_shadow`).
pub(crate) static DIRECTIONAL_SHADOW: Module = Module {
    name: "directional_shadow",
    source: sgl_post_fx::embed_wgsl!("directional_shadow.wgsl"),
    deps: &[&SHADOW_SAMPLING, &SHADOW_MASK_SLOTS],
};
/// The ray-traced shadow stage's slot table and its mask's layout
/// (`shading::shadow_mask`).
pub(crate) static SHADOW_MASK_SLOTS: Module = Module {
    name: "shadow_mask_slots",
    source: sgl_post_fx::embed_wgsl!("shadow_mask_slots.wgsl"),
    deps: &[],
};
/// The key a slot of the slot table holds. Reads `shadow_mask_slots`.
pub(crate) static SHADOW_MASK_SLOT_KEY: Module = Module {
    name: "shadow_mask_slot_key",
    source: sgl_post_fx::embed_wgsl!("shadow_mask_slot_key.wgsl"),
    deps: &[&SHADOW_MASK_SLOTS],
};
/// The opaque stage's lighting pass's group 3 while ray-traced shadows run:
/// the shadow mask and the slot table.
pub(crate) static BIND_SHADOW_MASK: Module = Module {
    name: "bind_shadow_mask",
    source: sgl_post_fx::embed_wgsl!("bind_shadow_mask.wgsl"),
    deps: &[&SHADOW_MASK_SLOTS],
};
/// The mask provider of the opaque stage's lighting pass while ray-traced
/// shadows run: `camera_shadow_mask` reads the mask. It depends on what
/// calls it (`LIGHTS`, `DIRECTIONAL_SHADOW`), never they on it, and a
/// program composes it or `SHADOW_MASK_NONE`, exactly one.
pub(crate) static SHADOW_MASK: Module = Module {
    name: "shadow_mask",
    source: sgl_post_fx::embed_wgsl!("shadow_mask.wgsl"),
    deps: &[
        &LIGHTS,
        &DIRECTIONAL_SHADOW,
        &BIND_SHADOW_MASK,
        &SHADOW_MASK_SLOT_KEY,
    ],
};
/// The mask provider of every other lit program: `camera_shadow_mask`
/// holds no slot, so every light takes the maps.
pub(crate) static SHADOW_MASK_NONE: Module = Module {
    name: "shadow_mask_none",
    source: sgl_post_fx::embed_wgsl!("shadow_mask_none.wgsl"),
    deps: &[&LIGHTS, &DIRECTIONAL_SHADOW],
};
/// The opaque stage's lighting pass's group 3 while contact shadows run:
/// the contact mask.
pub(crate) static BIND_CONTACT_SHADOW: Module = Module {
    name: "bind_contact_shadow",
    source: sgl_post_fx::embed_wgsl!("bind_contact_shadow.wgsl"),
    deps: &[],
};
/// The contact provider of the opaque stage's lighting pass while contact
/// shadows run: `camera_contact_shadow` reads the contact mask. It depends
/// on what calls it (`DIRECTIONAL_SHADOW`), never it on it, and a program
/// composes it or `CONTACT_SHADOW_NONE`, exactly one.
pub(crate) static CONTACT_SHADOW: Module = Module {
    name: "contact_shadow",
    source: sgl_post_fx::embed_wgsl!("contact_shadow.wgsl"),
    deps: &[&DIRECTIONAL_SHADOW, &BIND_CONTACT_SHADOW],
};
/// The contact provider of every other lit program: `camera_contact_shadow`
/// leaves the cascades' visibility as it is.
pub(crate) static CONTACT_SHADOW_NONE: Module = Module {
    name: "contact_shadow_none",
    source: sgl_post_fx::embed_wgsl!("contact_shadow_none.wgsl"),
    deps: &[&DIRECTIONAL_SHADOW],
};
/// A light as it reaches a receiver point: what each light builds and
/// `surface_direct_light` shades.
pub(crate) static LIGHT_SAMPLE: Module = Module {
    name: "light_sample",
    source: sgl_post_fx::embed_wgsl!("light_sample.wgsl"),
    deps: &[],
};
/// A rectangle light's integral over its face. Reads `lookup_tables` and
/// `environment_sampler`.
pub(crate) static RECT_LIGHT: Module = Module {
    name: "rect_light",
    source: sgl_post_fx::embed_wgsl!("rect_light.wgsl"),
    deps: &[&LOOKUP_TABLES],
};
/// The scene-light record and a light's shadow record.
pub(crate) static LIGHT_RECORDS: Module = Module {
    name: "light_records",
    source: sgl_post_fx::embed_wgsl!("light_records.wgsl"),
    deps: &[],
};
/// A view's clusters and the lookup of the one that holds a point. Reads
/// `view` and `clusters`.
pub(crate) static CLUSTERS: Module = Module {
    name: "clusters",
    source: sgl_post_fx::embed_wgsl!("clusters.wgsl"),
    deps: &[],
};
/// The decal record.
pub(crate) static DECAL_RECORDS: Module = Module {
    name: "decal_records",
    source: sgl_post_fx::embed_wgsl!("decal_records.wgsl"),
    deps: &[],
};
/// A texel of an image in the decal atlas, clamped inside the image. Reads
/// `decal_atlas` and `decal_sampler`.
pub(crate) static DECAL_ATLAS: Module = Module {
    name: "decal_atlas",
    source: sgl_post_fx::embed_wgsl!("decal_atlas.wgsl"),
    deps: &[],
};
/// The decals that change a surface before it is lit. Reads `clusters`,
/// `decals`, `decal_atlas` and `decal_sampler`.
pub(crate) static DECALS: Module = Module {
    name: "decals",
    source: sgl_post_fx::embed_wgsl!("decals.wgsl"),
    deps: &[&CLUSTERS, &DECAL_RECORDS, &DECAL_ATLAS],
};
/// A scene light's shadow in the local-light shadow atlas. Reads `frame`,
/// `local_shadows`, `local_shadow_atlas` and `shadow_sampler`.
pub(crate) static LOCAL_SHADOW: Module = Module {
    name: "local_shadow",
    source: sgl_post_fx::embed_wgsl!("local_shadow.wgsl"),
    deps: &[&LIGHT_RECORDS, &SHADOW_SAMPLING],
};
/// How a scene light reaches a receiver point: its range, distance and
/// cone, and a rectangle's half-space.
pub(crate) static LIGHT_REACH: Module = Module {
    name: "light_reach",
    source: sgl_post_fx::embed_wgsl!("light_reach.wgsl"),
    deps: &[&LIGHT_RECORDS],
};
/// A spot light's cookie: the image it projects from the decal atlas,
/// which scales its radiance. Reads `decal_atlas` and `decal_sampler`.
pub(crate) static LIGHT_COOKIE: Module = Module {
    name: "light_cookie",
    source: sgl_post_fx::embed_wgsl!("light_cookie.wgsl"),
    deps: &[&LIGHT_RECORDS, &DECAL_ATLAS],
};
/// The scene lights that reach a point, each as a `LightSample`. Reads
/// `view`, `lights`, `clusters`, the local-light shadows and the decal
/// atlas (a spot's cookie), and calls the program's mask provider
/// (`camera_shadow_mask`).
pub(crate) static LIGHTS: Module = Module {
    name: "lights",
    source: sgl_post_fx::embed_wgsl!("lights.wgsl"),
    deps: &[
        &LIGHT_RECORDS,
        &LIGHT_REACH,
        &LIGHT_COOKIE,
        &CLUSTERS,
        &LIGHT_SAMPLE,
        &LOCAL_SHADOW,
        &SHADOW_MASK_SLOTS,
    ],
};
/// A normal under a matrix by its cofactor (`cofactor_normal`): the drawn
/// instance's pose's (`object_normal`) and the deform stage's skin's.
pub(crate) static NORMAL_TRANSFORM: Module = Module {
    name: "normal_transform",
    source: sgl_post_fx::embed_wgsl!("normal_transform.wgsl"),
    deps: &[],
};
/// Reads `view` and the drawn instances' object records.
pub(crate) static VERTEX: Module = Module {
    name: "vertex",
    source: sgl_post_fx::embed_wgsl!("vertex.wgsl"),
    deps: &[&BIND_SCENE, &NORMAL_TRANSFORM],
};
/// The material's shader functions where SGL3D calls them: its vertex
/// function before the pose and the context of its surface function. Reads
/// `view`, `frame` and the object records, and calls the program's shader
/// provider (`programs::ProgramShader`).
pub(crate) static MATERIAL_SHADER: Module = Module {
    name: "material_shader",
    source: sgl_post_fx::embed_wgsl!("material_shader.wgsl"),
    deps: &[&VERTEX, &PBR, &shader::SHADER_CONTRACT],
};
/// The G-buffer's targets: their encode and decode functions. Its traced
/// lobe is the one `SPECULAR_LOBES` selects.
pub(crate) static BILATERAL: Module = Module {
    name: "bilateral",
    source: sgl_post_fx::embed_wgsl!("bilateral.wgsl"),
    deps: &[],
};

pub(crate) static GBUFFER: Module = Module {
    name: "gbuffer",
    source: sgl_post_fx::embed_wgsl!("gbuffer.wgsl"),
    deps: &[&SPECULAR_LOBES, &LUMINANCE, &OCTAHEDRAL],
};
/// Octahedral unit-vector encoding, which the G-buffer and the ambient
/// visibility's bent normal take.
pub(crate) static OCTAHEDRAL: Module = Module {
    name: "octahedral",
    source: sgl_post_fx::embed_wgsl!("octahedral.wgsl"),
    deps: &[],
};
/// The frame's ambient visibility word: its encode and decode functions
/// (`view::targets::AMBIENT_VISIBILITY_FORMAT`).
pub(crate) static AMBIENT_VISIBILITY: Module = Module {
    name: "ambient_visibility",
    source: sgl_post_fx::embed_wgsl!("ambient_visibility.wgsl"),
    deps: &[&OCTAHEDRAL],
};
/// The full-screen triangle: each vertex's corner and clip position, for a
/// vertex entry point of a pass's own.
pub(crate) static FULLSCREEN: Module = Module {
    name: "fullscreen",
    source: sgl_post_fx::embed_wgsl!("fullscreen.wgsl"),
    deps: &[],
};
/// The full-screen triangle's vertex entry point, which a pipeline is
/// created with as `FULLSCREEN_VS_ENTRY`.
pub(crate) static FULLSCREEN_VS: Module = Module {
    name: "fullscreen_vs",
    source: sgl_post_fx::embed_wgsl!("fullscreen_vs.wgsl"),
    deps: &[&FULLSCREEN],
};
pub(crate) const FULLSCREEN_VS_ENTRY: &str = "fullscreen_vs";
/// The scene source's layout: its records' words.
pub(crate) static SCENE_SOURCE: Module = Module {
    name: "scene_source",
    source: sgl_post_fx::embed_wgsl!("scene_source.wgsl"),
    deps: &[],
};
/// Deformation's records in the scene source and the deform stage's
/// dispatch.
pub(crate) static DEFORMATION: Module = Module {
    name: "deformation",
    source: sgl_post_fx::embed_wgsl!("deformation.wgsl"),
    deps: &[],
};
/// One texel of a BC7 block, as the GPU decodes it.
pub(crate) static BC7: Module = Module {
    name: "bc7",
    source: sgl_post_fx::embed_wgsl!("bc7.wgsl"),
    deps: &[],
};
/// A scene vertex pulled from the scene source, as an instance shows it:
/// deformed when it deforms. Reads `object`.
pub(crate) static VERTEX_PULL: Module = Module {
    name: "vertex_pull",
    source: sgl_post_fx::embed_wgsl!("vertex_pull.wgsl"),
    deps: &[&BIND_SCENE, &SCENE_RAYS, &DEFORMATION],
};

/// The lit shading library with scene ray queries, for compute fixtures on
/// either binding tier: group 0 is the lit layout, group
/// 1 the scene's object records and ray buffers. A fixture appends its entry
/// point and its own bindings at group 3.
#[cfg(test)]
pub(crate) fn lit_compute_library() -> String {
    lit_compute_with_maps(false)
}

#[cfg(test)]
pub(crate) fn lit_compute_with_maps(arrays: bool) -> String {
    compose_trace(
        &[
            &BIND_LIT,
            &SURFACE_RAY,
            &SHADOW_MASK_NONE,
            &CONTACT_SHADOW_NONE,
            &SCENE_RAYS_PORTABLE,
        ],
        arrays,
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod toon_tests;

pub(crate) mod scatter;
