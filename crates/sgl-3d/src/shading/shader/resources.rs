//! Game inputs in group 1 (material and HDR) or 3 (glow). The isolated contract has functions alone.
//! Only after the game's call graph passes validation do their bodies get
//! actual bindings. Thus no game code can reach the underlying globals.
use super::super::bind::{self, BindingTier};
use super::calls::reaches;
use crate::shader::ShaderError;
use std::fmt::Write;
use wgpu::{
    BindGroupLayoutEntry as Entry, BindingType, ShaderStages as Stages, TextureViewDimension as Dim,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Texture(Dim),
    Buffer,
    Ocean,
}

impl Kind {
    fn parameters(self) -> &'static str {
        match self {
            Self::Texture(Dim::D2) => "p:vec2<u32>",
            Self::Texture(_) => "p:vec3<u32>",
            Self::Buffer => "p:u32",
            Self::Ocean => "p:vec3f, spacing:f32",
        }
    }

    fn declaration(self) -> &'static str {
        match self {
            Self::Texture(Dim::D2) => "var $:texture_2d<f32>",
            Self::Texture(Dim::D2Array) => "var $:texture_2d_array<f32>",
            Self::Texture(Dim::D3) => "var $:texture_3d<f32>",
            Self::Buffer => "var<storage,read> $:array<vec4<f32>>",
            Self::Ocean => "var<storage,read> $:OceanSurface",
            _ => unreachable!(),
        }
    }

    fn read(self, field: &str) -> String {
        match self {
            Self::Ocean => format!("{field}_sample(p,spacing)"),
            Self::Buffer => format!("{field}[min(p,arrayLength(&{field})-1u)]"),
            Self::Texture(Dim::D2Array) => format!(
                "textureLoad({field},min(p.xy,textureDimensions({field})-1u),min(p.z,textureNumLayers({field})-1u),0)"
            ),
            Self::Texture(_) => {
                format!("textureLoad({field},min(p,textureDimensions({field})-1u),0)")
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Input {
    pub kind: Kind,
    stages: Stages,
    /// The field may change shading or coverage even with intact motion.
    pub shades: bool,
    pub binding: u32,
}

impl Input {
    pub fn vertex(self) -> bool {
        self.stages.contains(Stages::VERTEX)
    }
    fn entry(self, previous: bool) -> Entry {
        Entry {
            binding: self.binding + u32::from(previous),
            visibility: if previous {
                Stages::VERTEX
            } else {
                self.stages
            },
            ty: match self.kind {
                Kind::Buffer | Kind::Ocean => BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(if self.kind == Kind::Ocean {
                        crate::content::ocean::MIN_BINDING
                    } else {
                        16
                    }),
                },
                Kind::Texture(view_dimension) => BindingType::Texture {
                    view_dimension,
                    multisampled: false,
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                },
            },
            count: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Usage {
    Material(BindingTier),
    Effect,
    Glow(BindingTier),
}

/// The vertex still pulls scene geometry, but no raster fragment queries
/// ray instances or the ray source. Leave the ordinary group unchanged.
fn base(usage: Usage) -> Vec<Entry> {
    if !matches!(usage, Usage::Material(_)) {
        return Vec::new();
    }
    let mut entries = bind::scene_entries().to_vec();
    entries.retain(|e| e.binding != bind::group1::SCENE_INSTANCES);
    for entry in &mut entries {
        entry.visibility = if entry.binding == bind::group1::OBJECTS {
            Stages::VERTEX_FRAGMENT
        } else {
            Stages::VERTEX
        };
    }
    entries
}

pub(crate) fn layout(
    device: &wgpu::Device,
    usage: Usage,
    inputs: &[Input],
) -> wgpu::BindGroupLayout {
    let mut entries = base(usage);
    for &input in inputs {
        entries.push(input.entry(false));
        if input.vertex() {
            entries.push(input.entry(true));
        }
    }
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("game shader inputs"),
        entries: &entries,
    })
}

fn result(kind: Kind) -> &'static str {
    if kind == Kind::Ocean {
        "OceanSample"
    } else {
        "vec4<f32>"
    }
}

pub(crate) const WATER_WAVE: &str = include_str!("water_wave.wgsl");
pub(crate) fn ocean_type(kinds: &[Kind]) -> String {
    if kinds.contains(&Kind::Ocean) {
        "struct OceanSample { displacement:vec3f, normal:vec3f, slope:vec2f, folding:f32, foam:f32 }\n".into()
    } else {
        String::new()
    }
}

pub(crate) const OCEAN_SURFACE: &str = "
struct OceanHeader { tile:vec4f, eye:vec4f, options:vec4u }
struct OceanCell { displacement:vec4f, gradient:vec4f }
struct OceanSurface { header:OceanHeader, cells:array<OceanCell> }
";

pub(crate) fn ocean_accessor(field: &str) -> String {
    use crate::content::ocean::{BAND_RATIO, MAX_BANDS, MODES, SIDE};
    let bands = (0..MAX_BANDS)
        .map(|i| include_str!("ocean_band.wgsl").replace("$INDEX", &i.to_string()))
        .collect::<String>();
    include_str!("ocean.wgsl")
        .replace("$ACCUMULATE", &bands)
        .replace("$FIELD", field)
        .replace("$SIDE", &SIDE.to_string())
        .replace("$RADIUS", &(MODES / 2).to_string())
        .replace("$RATIO", &BAND_RATIO.to_string())
}

fn signature(slot: usize, kind: Kind, vertex: bool) -> String {
    let parameters = kind.parameters();
    let result = result(kind);
    if vertex {
        format!("fn shader_vertex_{slot}(ctx:VertexContext,{parameters})->{result}")
    } else {
        format!("fn shader_input_{slot}({parameters})->{result}")
    }
}

pub(super) fn signatures(kinds: &[Kind], usage: Usage) -> String {
    let mut text = ocean_type(kinds);
    if kinds.contains(&Kind::Buffer) {
        text.push_str(WATER_WAVE);
    }
    for (slot, &kind) in kinds.iter().enumerate() {
        for vertex in [false, true] {
            if vertex && !matches!(usage, Usage::Material(_)) {
                continue;
            }
            writeln!(
                text,
                "{} {{ return {}(); }}",
                signature(slot, kind, vertex),
                result(kind)
            )
            .unwrap();
        }
    }
    text
}

/// Emit only the stages found in the validated call graph. The previous
/// slot is vertex-only even for a field shared with masked coverage.
pub(super) fn compose(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    source: &mut String,
    kinds: &[Kind],
    usage: Usage,
    limits: &wgpu::Limits,
) -> Result<Vec<Input>, ShaderError> {
    if kinds.is_empty() && !matches!(usage, Usage::Glow(_)) {
        return Ok(Vec::new());
    }
    let (group, surface, mut binding) = match usage {
        Usage::Glow(_) => (3, "glow_fragment", 0),
        Usage::Effect => (1, "hdr_effect", 0),
        Usage::Material(_) => (1, "material_surface", bind::group1::OBJECT_SHADER_DATA + 1),
    };
    // material_context derives these fields from the displaced world point.
    // Motion cannot recover a colour or coverage change at that point.
    let vertex_shades = matches!(usage, Usage::Material(_))
        && (super::validate::changes_output(module, "material_vertex", |field| {
            field != "position"
        }) || super::validate::reads_context(
            module,
            info,
            Some(surface),
            |context, member| {
                context == "SurfaceContext"
                    && matches!(
                        member,
                        "position"
                            | "view_depth"
                            | "position_dx"
                            | "position_dy"
                            | "world_pixel_size"
                    )
            },
        ));
    let mut inputs = Vec::new();
    let mut text = ocean_type(kinds);
    if kinds.contains(&Kind::Buffer) {
        text.push_str(WATER_WAVE);
    }
    if kinds.contains(&Kind::Ocean) {
        text.push_str(OCEAN_SURFACE);
    }
    for (slot, &kind) in kinds.iter().enumerate() {
        let current = format!("shader_input_{slot}");
        let prior = format!("shader_vertex_{slot}");
        let calls = |root, name: &str| reaches(module, root, &[name]).is_some();
        let mut stages = Stages::empty();
        if matches!(usage, Usage::Material(_)) {
            if calls("material_vertex", &current) || calls(surface, &prior) {
                return Err(ShaderError::Input {
                    slot,
                    reason: "use shader_vertex_N(ctx,p) in vertices and shader_input_N(p) in surfaces",
                });
            }
            if calls("material_vertex", &prior) {
                stages |= Stages::VERTEX;
            }
        }
        if calls(surface, &current) {
            stages |= Stages::FRAGMENT;
        }
        if stages.is_empty() {
            return Err(ShaderError::Input {
                slot,
                reason: "no entry function reads this field",
            });
        }
        let input = Input {
            kind,
            stages,
            shades: stages.contains(Stages::FRAGMENT) || vertex_shades,
            binding,
        };
        let name = |index| format!("sgl_field_{index}");
        for index in binding..=binding + u32::from(input.vertex()) {
            writeln!(
                text,
                "@group({group}) @binding({index}) {};",
                kind.declaration().replace('$', &name(index))
            )
            .unwrap();
        }
        if kind == Kind::Ocean {
            for index in binding..=binding + u32::from(input.vertex()) {
                text.push_str(&ocean_accessor(&name(index)));
            }
        }
        let read = kind.read(&name(binding));
        if input.vertex() {
            writeln!(
                text,
                "{} {{\n if ctx.previous {{\n  return {};\n }}\n return {read};\n}}",
                signature(slot, kind, true),
                kind.read(&name(binding + 1))
            )
            .unwrap();
        }
        if stages.contains(Stages::FRAGMENT) {
            writeln!(
                text,
                "{} {{\n return {read};\n}}",
                signature(slot, kind, false)
            )
            .unwrap();
        }
        inputs.push(input);
        binding += 1 + u32::from(input.vertex());
    }
    if binding > limits.max_bindings_per_bind_group {
        return Err(ShaderError::Limit {
            resource: if group == 3 {
                "group 3 binding range"
            } else {
                "group 1 binding range"
            },
            required: binding,
            limit: limits.max_bindings_per_bind_group,
        });
    }
    check_limits(usage, inputs.iter().copied(), limits, Default::default())?;
    text.push_str(source);
    *source = text;
    Ok(inputs)
}

pub(crate) fn check_limits(
    usage: Usage,
    inputs: impl ExactSizeIterator<Item = Input>,
    limits: &wgpu::Limits,
    modifiers: crate::shading::material::Modifiers,
) -> Result<(), ShaderError> {
    let limit = |resource, required, limit| {
        if required > limit {
            Err(ShaderError::Limit {
                resource,
                required,
                limit,
            })
        } else {
            Ok(())
        }
    };
    let mut sampled_limit = limits.max_sampled_textures_per_shader_stage;
    let mut entries = base(usage);
    if let Usage::Material(tier) = usage {
        if tier == BindingTier::Basic {
            sampled_limit = sampled_limit.min(tier.sampled_textures());
        }
        entries.extend(bind::water_frame_entries(true));
        entries.extend(bind::group2::entries_for(tier, modifiers));
        // Blending has the most sampled textures. Pulled casters have
        // the most vertex storage buffers. Neither consumes the other's budget.
        entries.extend(bind::blended_entries(tier));
        entries.extend(bind::caster_positions_entries());
    } else if let Usage::Glow(tier) = usage {
        sampled_limit = sampled_limit.min(tier.sampled_textures());
        entries.extend(bind::water_frame_entries(false));
        entries.extend(crate::shading::glow::depth_entries());
        entries.push(crate::shading::glow::params_entry());
        limit(
            "dynamic uniforms",
            1,
            limits.max_dynamic_uniform_buffers_per_pipeline_layout,
        )?;
        limit(
            "bind groups",
            if inputs.len() == 0 { 3 } else { 4 },
            limits.max_bind_groups,
        )?;
    } else {
        entries.extend(crate::shading::hdr_effect::frame_entries());
    }
    for input in inputs {
        entries.push(input.entry(false));
        if input.vertex() {
            entries.push(input.entry(true));
        }
    }
    for stage in [Stages::VERTEX, Stages::FRAGMENT] {
        let mut sampled = 0;
        let mut storage_textures = 0;
        let mut storage = 0;
        let mut uniforms = 0;
        for e in entries.iter().filter(|e| e.visibility.contains(stage)) {
            match e.ty {
                BindingType::Texture { .. } => sampled += 1,
                BindingType::StorageTexture { .. } => storage_textures += 1,
                BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { .. },
                    ..
                } => storage += 1,
                BindingType::Buffer { .. } => uniforms += 1,
                _ => {}
            }
        }
        limit(
            "uniform buffers per stage",
            uniforms,
            limits.max_uniform_buffers_per_shader_stage,
        )?;
        limit("sampled textures per stage", sampled, sampled_limit)?;
        limit(
            "storage textures per stage",
            storage_textures,
            limits.max_storage_textures_per_shader_stage,
        )?;
        // A pulled caster binds one geometry stream and the positions
        // slab counted above. Indexed geometry uses two streams instead.
        let streams = u32::from(stage == Stages::VERTEX && usage != Usage::Effect);
        limit(
            "buffers and vertex streams per stage",
            uniforms + storage + streams,
            limits.max_buffers_and_acceleration_structures_per_shader_stage,
        )?;
        limit(
            "storage buffers per stage",
            storage,
            limits.max_storage_buffers_per_shader_stage,
        )?;
    }
    Ok(())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn ocean_normal_follows_displaced_tangents_and_stays_finite_at_folds() {
    use crate::{
        content::ocean::{Header, SIDE},
        test_support,
    };
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let scene = crate::Scene::new(&device, &queue);
    let source = format!(
        "{}{}{}
@group(0) @binding(3) var<storage,read> sea:OceanSurface;
@group(0) @binding(4) var<storage,read_write> output:array<vec4f>;
@compute @workgroup_size(1) fn observe(@builtin(workgroup_id) id:vec3u) {{
    let wave=sea_sample(vec3f(f32(id.x),0.,0.),0.);
    output[id.x]=vec4f(wave.normal,wave.folding);
}}",
        ocean_type(&[Kind::Ocean]),
        OCEAN_SURFACE,
        ocean_accessor("sea")
    );
    // Unit cells. The first is an X wave at pi/3 with kA=0.8, the
    // second a collapsed cusp, the third a reversed tangent.
    let header = Header {
        tile: [0., 0., SIDE as f32, 8.],
        eye: [0.; 4],
        options: [1, 0, 0, 0],
    };
    let mut data = bytemuck::bytes_of(&header).to_vec();
    let mut cells = vec![[0f32; 8]; SIDE * SIDE];
    cells[0][3] = -0.4 * 3f32.sqrt();
    cells[0][5] = -0.4;
    cells[1][5] = -1.;
    cells[2][5] = -1.2;
    data.extend_from_slice(bytemuck::cast_slice(&cells));
    let samples = test_support::observe_surface(&device, &queue, &scene, &data, &source, 3, 3);
    let [x, y, z, _] = samples[0];
    assert!((-x / y + 1.1547005).abs() < 1e-5 && z.abs() < 1e-6 && y > 0.);
    assert!(glam::Vec3::from_slice(&samples[0]).is_normalized());
    for s in &samples[1..] {
        assert!(
            s[3] >= 1. && glam::Vec3::from_slice(s) == glam::Vec3::Y,
            "{s:?}"
        );
    }
}
