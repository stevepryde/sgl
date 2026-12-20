//! Import of glTF `VRMC_springBone` 1.0 metadata into [`SpringSystem`].
//!
//! Follows the VRM 1.0 `VRMC_springBone` specification (`specVersion == "1.0"`).
//! Classifies extension presence and version once from `gltf-json`'s root
//! extension map (no second JSON parse), and validates every collider,
//! collider group, spring, joint, node hierarchy path, and centre node.
use glam::Vec3;
use serde_json::{Map, Value};

use super::super::asset::Result;
use super::super::spring_bones::{
    Collider, ColliderGroup, ColliderShape, Spring, SpringJoint, SpringSystem, topology,
};
use super::{Budget, Ignored};

/// The extension's name, as `extensionsUsed` / `extensionsRequired` list it.
pub(super) const EXTENSION: &str = "VRMC_springBone";
pub(super) const EXTENDED_COLLIDER: &str = "VRMC_springBone_extended_collider";
const SUPPORTED_SPEC_VERSION: &str = "1.0";

/// How the document declares and carries `VRMC_springBone`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ExtensionState {
    /// Neither declared nor present.
    Absent,
    /// Declared with valid `specVersion == "1.0"` (optional or required).
    V1 { extended_required: bool },
    /// Declared as optional (not required) with an unsupported `specVersion`;
    /// skip the entire extension and list it once in `Asset::ignored`.
    UnsupportedOptional,
}

/// Classifies `VRMC_springBone` from the already-parsed `gltf::json::Root`.
///
/// Runs before `extensions_required` is cleared so unsupported required
/// versions and malformed declarations/headers fail deterministically.
pub(super) fn classify(root: &gltf::json::Root) -> Result<ExtensionState> {
    let in_used = root.extensions_used.iter().any(|name| name == EXTENSION);
    let in_required = root
        .extensions_required
        .iter()
        .any(|name| name == EXTENSION);
    let payload = root
        .extensions
        .as_ref()
        .and_then(|extensions| extensions.others.get(EXTENSION));

    let extended_used = root
        .extensions_used
        .iter()
        .any(|name| name == EXTENDED_COLLIDER);
    let extended_required = root
        .extensions_required
        .iter()
        .any(|name| name == EXTENDED_COLLIDER);
    if extended_required && !extended_used {
        return Err(
            format!("{EXTENDED_COLLIDER} is required but absent from extensionsUsed").into(),
        );
    }
    if extended_used && !in_used {
        return Err(format!("{EXTENDED_COLLIDER} requires {EXTENSION} in extensionsUsed").into());
    }
    if in_required && !in_used {
        return Err(format!(
            "{EXTENSION} is listed in extensionsRequired without being listed in extensionsUsed"
        )
        .into());
    }
    if !in_used {
        if payload.is_some() {
            return Err(format!(
                "{EXTENSION} payload is present in extensions without being listed in extensionsUsed"
            )
            .into());
        }
        return Ok(ExtensionState::Absent);
    }
    let Some(payload) = payload else {
        return Err(format!(
            "{EXTENSION} is listed in extensionsUsed but the document has no {EXTENSION} payload"
        )
        .into());
    };
    let object = payload
        .as_object()
        .ok_or_else(|| format!("{EXTENSION} payload must be a JSON object"))?;
    let version = object
        .get("specVersion")
        .ok_or_else(|| format!("{EXTENSION}: missing required field specVersion"))?;
    let version = version
        .as_str()
        .ok_or_else(|| format!("{EXTENSION}: field specVersion must be a string"))?;
    if version == SUPPORTED_SPEC_VERSION {
        let has_extended = object
            .get("colliders")
            .and_then(Value::as_array)
            .is_some_and(|colliders| {
                colliders
                    .iter()
                    .any(|item| extended_collider(item).is_some())
            });
        if has_extended != extended_used {
            return Err(format!(
                "{EXTENDED_COLLIDER}: collider payload and extensionsUsed declaration must both be present"
            ).into());
        }
        return Ok(ExtensionState::V1 { extended_required });
    }
    if in_required || extended_required {
        return Err(format!(
            "the file requires glTF extension {EXTENSION} with unsupported specVersion \"{version}\" (only \"{SUPPORTED_SPEC_VERSION}\" is supported)"
        )
        .into());
    }
    Ok(ExtensionState::UnsupportedOptional)
}

/// Reads and validates `VRMC_springBone` 1.0 from `document` against the
/// already-validated node tree `parents`.
pub(super) fn read(
    document: &gltf::Document,
    parents: &[Option<usize>],
    budget: &mut Budget,
    extended_required: bool,
    ignored: &mut Vec<Ignored>,
) -> Result<SpringSystem> {
    let payload = document
        .extension_value(EXTENSION)
        .ok_or_else(|| format!("{EXTENSION}: missing payload"))?;
    let object = payload
        .as_object()
        .ok_or_else(|| format!("{EXTENSION} payload must be a JSON object"))?;
    let node_count = parents.len();

    let mut ignored_extended = false;
    let colliders = read_array(
        budget,
        optional_nonempty_array(object, "colliders", EXTENSION)?.unwrap_or_default(),
        |_, index, item| {
            read_collider(
                item,
                index,
                node_count,
                extended_required,
                &mut ignored_extended,
            )
        },
    )?;
    if ignored_extended {
        ignored.push(Ignored::Extension(EXTENDED_COLLIDER.to_owned()));
    }
    let collider_groups = read_array(
        budget,
        optional_nonempty_array(object, "colliderGroups", EXTENSION)?.unwrap_or_default(),
        |budget, index, item| read_collider_group(item, index, colliders.len(), budget),
    )?;
    let springs = read_array(
        budget,
        optional_nonempty_array(object, "springs", EXTENSION)?.unwrap_or_default(),
        |budget, index, item| read_spring(item, index, node_count, collider_groups.len(), budget),
    )?;

    topology::compile(
        node_count,
        |node| parents[node],
        springs
            .iter()
            .map(|spring| (spring.joints.as_slice(), spring.center)),
    )
    .map_err(|error| {
        let field = match error.joint {
            Some(index) => format!("joints[{index}].node"),
            None => "center".to_owned(),
        };
        format!(
            "{EXTENSION}.springs[{}].{field}: {}",
            error.chain, error.cause
        )
    })?;

    Ok(SpringSystem {
        springs,
        colliders,
        collider_groups,
    })
}

fn extended_collider(value: &Value) -> Option<&Value> {
    value.get("extensions")?.get(EXTENDED_COLLIDER)
}

fn read_collider(
    value: &Value,
    index: usize,
    node_count: usize,
    extended_required: bool,
    ignored_extended: &mut bool,
) -> Result<Collider> {
    let ctx = format!("{EXTENSION}.colliders[{index}]");
    let object = value
        .as_object()
        .ok_or_else(|| format!("{ctx} must be a JSON object"))?;
    let node = required_index(object, "node", node_count, &ctx)?;
    // VRM requires a valid base shape even when the extension overrides it.
    let base = object
        .get("shape")
        .ok_or_else(|| format!("{ctx}: missing required field shape"))?;
    let mut shape = read_shape(base, &ctx, false)?;
    if let Some(extension) = extended_collider(value) {
        let ctx = format!("{ctx}.extensions.{EXTENDED_COLLIDER}");
        let version = extension
            .get("specVersion")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("{ctx}.specVersion must be a string"))?;
        if version != SUPPORTED_SPEC_VERSION {
            if extended_required {
                return Err(format!("{ctx}: unsupported specVersion {version}").into());
            }
            *ignored_extended = true;
        } else if let Some(overrides) = extension.get("shape") {
            let extended = read_shape(overrides, &ctx, true)?;
            let inside = overrides
                .get("sphere")
                .or_else(|| overrides.get("capsule"))
                .and_then(|shape| shape.get("inside"))
                .map(|v| {
                    v.as_bool()
                        .ok_or_else(|| format!("{ctx}.shape: inside must be a boolean"))
                })
                .transpose()?
                .unwrap_or(false);
            if !inside {
                shape = extended;
            } else if extended_required {
                return Err(format!("{ctx}: inside colliders are unsupported").into());
            } else {
                *ignored_extended = true;
            }
        }
    }
    Ok(Collider { node, shape })
}

fn read_shape(shape_value: &Value, ctx: &str, extended: bool) -> Result<ColliderShape> {
    let shape_object = shape_value
        .as_object()
        .ok_or_else(|| format!("{ctx}.shape must be a JSON object"))?;
    let has_sphere = shape_object.contains_key("sphere");
    let has_capsule = shape_object.contains_key("capsule");
    let has_plane = shape_object.contains_key("plane");
    if (has_plane && !extended)
        || [has_sphere, has_capsule, has_plane]
            .into_iter()
            .filter(|&present| present)
            .count()
            != 1
    {
        return Err(
            format!("{ctx}.shape must contain exactly one supported collider shape").into(),
        );
    }
    let shape = if has_plane {
        let ctx = format!("{ctx}.shape.plane");
        let plane = shape_object["plane"]
            .as_object()
            .ok_or_else(|| format!("{ctx} must be a JSON object"))?;
        let offset = optional_vec3(plane, "offset", Vec3::ZERO, &ctx)?;
        let normal = optional_vec3(plane, "normal", Vec3::Z, &ctx)?;
        if !normal.is_normalized() {
            return Err(format!("{ctx}.normal must be a unit vector").into());
        }
        ColliderShape::Plane { offset, normal }
    } else if has_sphere {
        let sphere_ctx = format!("{ctx}.shape.sphere");
        let sphere = shape_object["sphere"]
            .as_object()
            .ok_or_else(|| format!("{sphere_ctx} must be a JSON object"))?;
        let offset = optional_vec3(sphere, "offset", Vec3::ZERO, &sphere_ctx)?;
        let radius = optional_nonnegative_f32(sphere, "radius", 0.0, &sphere_ctx)?;
        ColliderShape::Sphere {
            center: offset,
            radius,
        }
    } else {
        let capsule_ctx = format!("{ctx}.shape.capsule");
        let capsule = shape_object["capsule"]
            .as_object()
            .ok_or_else(|| format!("{capsule_ctx} must be a JSON object"))?;
        let offset = optional_vec3(capsule, "offset", Vec3::ZERO, &capsule_ctx)?;
        let tail = optional_vec3(capsule, "tail", Vec3::ZERO, &capsule_ctx)?;
        let radius = optional_nonnegative_f32(capsule, "radius", 0.0, &capsule_ctx)?;
        ColliderShape::Capsule {
            head: offset,
            tail,
            radius,
        }
    };
    Ok(shape)
}

fn read_collider_group(
    value: &Value,
    index: usize,
    collider_count: usize,
    budget: &mut Budget,
) -> Result<ColliderGroup> {
    let ctx = format!("{EXTENSION}.colliderGroups[{index}]");
    let object = value
        .as_object()
        .ok_or_else(|| format!("{ctx} must be a JSON object"))?;
    let name = optional_string(object, "name", &ctx, budget)?;
    let list = required_nonempty_array(object, "colliders", &ctx)?;
    let colliders = read_array(budget, list, |_, entry, item| {
        parse_index(
            item,
            collider_count,
            &format!("{ctx}.colliders[{entry}]"),
            "collider",
        )
    })?;
    Ok(ColliderGroup { name, colliders })
}

fn read_spring(
    value: &Value,
    index: usize,
    node_count: usize,
    group_count: usize,
    budget: &mut Budget,
) -> Result<Spring> {
    let ctx = format!("{EXTENSION}.springs[{index}]");
    let object = value
        .as_object()
        .ok_or_else(|| format!("{ctx} must be a JSON object"))?;
    let name = optional_string(object, "name", &ctx, budget)?;
    let joint_items = required_nonempty_array(object, "joints", &ctx)?;
    let joints = read_array(budget, joint_items, |_, joint_index, item| {
        read_joint(item, &ctx, joint_index, node_count)
    })?;
    let collider_groups = read_array(
        budget,
        optional_nonempty_array(object, "colliderGroups", &ctx)?.unwrap_or_default(),
        |_, entry, item| {
            parse_index(
                item,
                group_count,
                &format!("{ctx}.colliderGroups[{entry}]"),
                "colliderGroup",
            )
        },
    )?;
    let center = match object.get("center") {
        Some(val) => Some(parse_index(
            val,
            node_count,
            &format!("{ctx}.center"),
            "node",
        )?),
        None => None,
    };
    Ok(Spring {
        name,
        joints,
        collider_groups,
        center,
        max_angle: None,
    })
}

fn read_joint(
    value: &Value,
    spring_ctx: &str,
    joint_index: usize,
    node_count: usize,
) -> Result<SpringJoint> {
    let ctx = format!("{spring_ctx}.joints[{joint_index}]");
    let object = value
        .as_object()
        .ok_or_else(|| format!("{ctx} must be a JSON object"))?;
    let node = required_index(object, "node", node_count, &ctx)?;
    let radius = optional_nonnegative_f32(object, "hitRadius", 0.0, &ctx)?;
    let stiffness = optional_nonnegative_f32(object, "stiffness", 1.0, &ctx)?;
    let gravity_power = optional_nonnegative_f32(object, "gravityPower", 0.0, &ctx)?;
    let gravity_dir = optional_vec3(object, "gravityDir", Vec3::NEG_Y, &ctx)?;
    let drag = optional_drag(object, "dragForce", 0.5, &ctx)?;
    let product = gravity_dir * gravity_power;
    if !product.is_finite() {
        return Err(format!("{ctx}: gravityDir * gravityPower overflows finite f32 range").into());
    }
    let gravity = if gravity_power == 0.0 {
        Vec3::ZERO
    } else {
        product
    };
    Ok(SpringJoint {
        node,
        stiffness,
        drag,
        gravity,
        radius,
    })
}

/// Charge each retained array before reserving its storage, including
/// nested joint and index arrays. Names are charged before copying below.
fn read_array<T>(
    budget: &mut Budget,
    items: &[Value],
    mut read: impl FnMut(&mut Budget, usize, &Value) -> Result<T>,
) -> Result<Vec<T>> {
    budget.charge_count(items.len() as u64, size_of::<T>() as u64)?;
    let mut values = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        values.push(read(budget, index, item)?);
    }
    Ok(values)
}

fn optional_nonempty_array<'a>(
    object: &'a Map<String, Value>,
    field: &str,
    ctx: &str,
) -> Result<Option<&'a [Value]>> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    let array = value
        .as_array()
        .ok_or_else(|| format!("{ctx}.{field} must be a JSON array"))?;
    if array.is_empty() {
        return Err(format!("{ctx}.{field} must contain at least one element").into());
    }
    Ok(Some(array.as_slice()))
}

fn required_nonempty_array<'a>(
    object: &'a Map<String, Value>,
    field: &str,
    ctx: &str,
) -> Result<&'a [Value]> {
    let value = object
        .get(field)
        .ok_or_else(|| format!("{ctx}: missing required field {field}"))?;
    let array = value
        .as_array()
        .ok_or_else(|| format!("{ctx}.{field} must be a JSON array"))?;
    if array.is_empty() {
        return Err(format!("{ctx}.{field} must contain at least one element").into());
    }
    Ok(array.as_slice())
}

fn optional_string(
    object: &Map<String, Value>,
    field: &str,
    ctx: &str,
    budget: &mut Budget,
) -> Result<Option<String>> {
    let Some(value) = object.get(field) else {
        return Ok(None);
    };
    let text = value
        .as_str()
        .ok_or_else(|| format!("{ctx}.{field} must be a string"))?;
    budget.charge(text.len() as u64)?;
    Ok(Some(text.to_owned()))
}

fn required_index(
    object: &Map<String, Value>,
    field: &str,
    limit: usize,
    ctx: &str,
) -> Result<usize> {
    let value = object
        .get(field)
        .ok_or_else(|| format!("{ctx}: missing required field {field}"))?;
    parse_index(value, limit, &format!("{ctx}.{field}"), field)
}

fn parse_index(value: &Value, limit: usize, ctx: &str, kind: &str) -> Result<usize> {
    let raw = value
        .as_u64()
        .ok_or_else(|| format!("{ctx} must be a non-negative integer"))?;
    let index = usize::try_from(raw)
        .ok()
        .filter(|&index| index < limit)
        .ok_or_else(|| format!("{ctx}: {kind} index {raw} is out of range (count {limit})"))?;
    Ok(index)
}

fn parse_number(value: &Value, ctx: &str) -> Result<f64> {
    let raw = value
        .as_f64()
        .ok_or_else(|| format!("{ctx} must be a finite number"))?;
    if !raw.is_finite() || raw.abs() > f64::from(f32::MAX) {
        return Err(format!("{ctx} must be a finite f32 number").into());
    }
    Ok(raw)
}

fn optional_nonnegative_f32(
    object: &Map<String, Value>,
    field: &str,
    default: f32,
    ctx: &str,
) -> Result<f32> {
    let Some(value) = object.get(field) else {
        return Ok(default);
    };
    let field_ctx = format!("{ctx}.{field}");
    let number = parse_number(value, &field_ctx)?;
    if number < 0.0 {
        return Err(format!("{field_ctx} must be nonnegative").into());
    }
    Ok(number as f32)
}

fn optional_drag(object: &Map<String, Value>, field: &str, default: f32, ctx: &str) -> Result<f32> {
    let Some(value) = object.get(field) else {
        return Ok(default);
    };
    let field_ctx = format!("{ctx}.{field}");
    let number = parse_number(value, &field_ctx)?;
    if !(0.0..=1.0).contains(&number) {
        return Err(format!("{field_ctx} must be within 0..=1").into());
    }
    Ok(number as f32)
}

fn optional_vec3(
    object: &Map<String, Value>,
    field: &str,
    default: Vec3,
    ctx: &str,
) -> Result<Vec3> {
    let Some(value) = object.get(field) else {
        return Ok(default);
    };
    let field_ctx = format!("{ctx}.{field}");
    let array = value
        .as_array()
        .ok_or_else(|| format!("{field_ctx} must be a 3-element number array"))?;
    if array.len() != 3 {
        return Err(format!("{field_ctx} must have exactly 3 elements").into());
    }
    Ok(Vec3::new(
        parse_number(&array[0], &format!("{field_ctx}[0]"))? as f32,
        parse_number(&array[1], &format!("{field_ctx}[1]"))? as f32,
        parse_number(&array[2], &format!("{field_ctx}[2]"))? as f32,
    ))
}
