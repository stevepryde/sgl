//! Group 1 of a game program. The isolated contract has functions alone.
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
}

impl Kind {
    fn coordinate(self) -> &'static str {
        match self {
            Self::Texture(Dim::D2) => "vec2<u32>",
            Self::Texture(_) => "vec3<u32>",
            Self::Buffer => "u32",
        }
    }

    fn declaration(self) -> &'static str {
        match self {
            Self::Texture(Dim::D2) => "var $:texture_2d<f32>",
            Self::Texture(Dim::D2Array) => "var $:texture_2d_array<f32>",
            Self::Texture(Dim::D3) => "var $:texture_3d<f32>",
            Self::Buffer => "var<storage,read> $:array<vec4<f32>>",
            _ => unreachable!(),
        }
    }

    fn read(self, field: &str) -> String {
        match self {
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
                Kind::Buffer => BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(16),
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
}

/// The vertex still pulls scene geometry, but no raster fragment queries
/// ray instances or the ray source. Leave the ordinary group unchanged.
fn base(usage: Usage) -> Vec<Entry> {
    if usage == Usage::Effect {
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

fn signature(slot: usize, kind: Kind, vertex: bool) -> String {
    let coord = kind.coordinate();
    if vertex {
        format!("fn shader_vertex_{slot}(ctx:VertexContext,p:{coord})->vec4<f32>")
    } else {
        format!("fn shader_input_{slot}(p:{coord})->vec4<f32>")
    }
}

pub(super) fn signatures(kinds: &[Kind], usage: Usage) -> String {
    let mut text = String::new();
    for (slot, &kind) in kinds.iter().enumerate() {
        for vertex in [false, true] {
            if vertex && usage == Usage::Effect {
                continue;
            }
            writeln!(
                text,
                "{} {{ return vec4<f32>(); }}",
                signature(slot, kind, vertex)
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
    if kinds.is_empty() {
        return Ok(Vec::new());
    }
    let surface = if usage == Usage::Effect {
        "hdr_effect"
    } else {
        "material_surface"
    };
    let mut binding = if usage == Usage::Effect {
        0
    } else {
        bind::group1::OBJECT_SHADER_DATA + 1
    };
    // material_context derives both fields from the displaced world point.
    // Motion cannot recover a colour or coverage change at that point.
    let vertex_shades = usage != Usage::Effect
        && (super::validate::changes_output(module, "material_vertex", |field| {
            field != "position"
        }) || super::validate::reads_context(
            module,
            info,
            Some(surface),
            |context, member| {
                context == "SurfaceContext" && matches!(member, "position" | "view_depth")
            },
        ));
    let mut inputs = Vec::new();
    let mut text = String::new();
    for (slot, &kind) in kinds.iter().enumerate() {
        let current = format!("shader_input_{slot}");
        let prior = format!("shader_vertex_{slot}");
        let calls = |root, name: &str| reaches(module, root, &[name]).is_some();
        let mut stages = Stages::empty();
        if usage != Usage::Effect {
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
                "@group(1) @binding({index}) {};",
                kind.declaration().replace('$', &name(index))
            )
            .unwrap();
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
    check_limits(usage, &inputs, binding, limits)?;
    text.push_str(source);
    *source = text;
    Ok(inputs)
}

fn check_limits(
    usage: Usage,
    inputs: &[Input],
    end: u32,
    limits: &wgpu::Limits,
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
    limit(
        "group 1 binding range",
        end,
        limits.max_bindings_per_bind_group,
    )?;
    let mut entries = base(usage);
    if let Usage::Material(tier) = usage {
        entries.extend(bind::lit_entries());
        entries.extend(bind::group2::material_entries(tier));
        // Blending has the most sampled textures. Pulled casters have
        // the most vertex storage buffers. Neither consumes the other's budget.
        entries.extend(bind::blended_entries(tier));
        entries.extend(bind::caster_positions_entries());
    } else {
        entries.extend(crate::shading::hdr_effect::frame_entries());
    }
    for &input in inputs {
        entries.push(input.entry(false));
        if input.vertex() {
            entries.push(input.entry(true));
        }
    }
    for stage in [Stages::VERTEX, Stages::FRAGMENT] {
        let mut sampled = 0;
        let mut storage = 0;
        let mut uniforms = 0;
        for e in entries.iter().filter(|e| e.visibility.contains(stage)) {
            match e.ty {
                BindingType::Texture { .. } => sampled += 1,
                BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { .. },
                    ..
                } => storage += 1,
                BindingType::Buffer { .. } => uniforms += 1,
                _ => {}
            }
        }
        limit(
            "sampled textures per stage",
            sampled,
            limits.max_sampled_textures_per_shader_stage,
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
