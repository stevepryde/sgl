use super::validate_sky_layer;
use crate::shader::ShaderError;
use wasm_bindgen_test::wasm_bindgen_test;

fn source(fields: &str, body: &str) -> String {
    format!(
        "struct SkyLayerParams {{ {fields} }}
        fn sky_layer(base:vec3f,ctx:SkyLayerContext,p:SkyLayerParams)->vec3f {{ {body} }}"
    )
}

// The material contract allows derivatives in a fragment. A sky layer
// also has to work in a compute capture without access to stage resources.
#[wasm_bindgen_test(unsupported = test)]
fn sky_layer_shader_contract() {
    let valid = source(
        "gain:f32, tint:vec3f",
        "return base+p.tint*p.gain*ctx.ray_dir.y;",
    );
    let (layout, animated) = validate_sky_layer(&valid).unwrap();
    assert_eq!(layout.fields[1].offset, 16);
    assert_eq!(layout.size, 32);
    assert!(!animated);
    let timed = source("gain:f32", "return base+vec3f(clock(ctx));")
        + "fn clock(c:SkyLayerContext)->f32{return c.phase;}";
    assert!(validate_sky_layer(&timed).unwrap().1);
    assert!(matches!(
        validate_sky_layer(&source("v:array<vec4f,7>", "return base;")),
        Err(ShaderError::ParamsTooLarge { .. })
    ));
    assert!(matches!(
        validate_sky_layer(&source(
            "v:f32",
            "var x=base;for(var i=0u;i<257u;i++){x+=base;}return x;"
        )),
        Err(ShaderError::LoopBudget { .. })
    ));
    for prefix in [
        "var<private> state:f32;",
        "@group(0) @binding(0) var tex:texture_2d<f32>;",
        "const frame=1.;",
    ] {
        assert!(
            validate_sky_layer(&format!("{prefix}{valid}")).is_err(),
            "{prefix}"
        );
    }
    for body in [
        "return dpdx(base);",
        "discard;",
        "return frame.backdrop_color;",
        "loop{}",
    ] {
        assert!(
            validate_sky_layer(&source("v:f32", body)).is_err(),
            "{body}"
        );
    }
}

#[wasm_bindgen_test(unsupported = test)]
fn sky_layer_rejects_forbidden_operations_in_unused_helpers() {
    let layer = source("v:f32", "return base;");
    for helper in [
        "fn unused(x:f32)->f32{return dpdx(x);}",
        "fn unused(t:texture_2d<f32>){}",
        "fn unused(s:sampler){}",
    ] {
        assert!(
            matches!(
                validate_sky_layer(&format!("{helper}{layer}")),
                Err(ShaderError::Validate { .. })
            ),
            "{helper}"
        );
    }
}
