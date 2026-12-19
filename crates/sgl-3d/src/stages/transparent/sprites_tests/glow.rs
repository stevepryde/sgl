//! Real transparent draws, sharing the sprite fixtures and raw readbacks.
use super::*;
use crate::effects::{Glow, GlowBatch, GlowBlend, GlowShader};

fn ribbon(left: f32, right: f32, z: f32, color: [f32; 4]) -> [Glow; 6] {
    [
        (left, -2.),
        (right, -2.),
        (right, 2.),
        (left, -2.),
        (right, 2.),
        (left, 2.),
    ]
    .map(|(x, y)| Glow {
        position: [x, y, z],
        color,
        uv: [(x - left) / (right - left), 0.],
        ..Default::default()
    })
}
fn blended(vertices: &[Glow]) -> GlowBatch<'_> {
    GlowBatch {
        blend: GlowBlend::Blended,
        ..GlowBatch::new(vertices)
    }
}
fn source(body: &str) -> crate::ShaderSource {
    crate::ShaderSource {
        label: "ribbon".into(),
        wgsl: format!(
            "struct GlowParams{{offset:f32}} fn glow_fragment(c:vec4f,ctx:GlowContext,p:GlowParams)->vec4f{{{body}}}"
        ),
    }
}
const CENTRE: Vec2 = Vec2::splat(32.);

#[test]
fn glow_blends_over_a_bright_background() {
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let mut s = Scene::new(&d, &q);
    square(&d, &q, &mut s, -6., [-4., 4.], [1.; 4]);
    let mut frames = Frames::new(&d, &q, settings(settings::Antialiasing::Off));
    let red = ribbon(-2., 2., -4., [1., 0., 0., 0.5]);
    for (b, expected) in [
        (blended(&red), [1., 0.5, 0.5]),
        (GlowBatch::new(&red), [1.5, 1., 1.]),
    ] {
        s.update_effects(&d, &q, &[b]).unwrap();
        frames.render(&d, &q, &mut s, camera(Vec3::ZERO, Vec3::NEG_Z));
        let rgb = at(&frames.composite(&d, &q), CENTRE);
        assert!(near(rgb, expected), "{rgb:?}");
    }
}

#[test]
fn tapered_glow_bounds_coverage_before_fade_but_preserves_additive_intensity() {
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&d, &q);
    square(&d, &q, &mut scene, -6., [-4., 4.], [1.; 4]);
    let mut frames = Frames::new(&d, &q, settings(settings::Antialiasing::Off));
    let mut red = ribbon(-2., 2., -4., [1., 0., 0., 4.]);
    for v in &mut red {
        v.uv[1] = -1.;
        v.kind = crate::effects::GlowKind::Tapered {
            profile: crate::effects::GlowProfile {
                taper: 200.,
                ripple_amplitude: 0.,
                ripple_frequency: [0.; 2],
            },
        };
    }
    // Negative v clamps to whole taper (1.0) without pow overflow, while
    // vertex alpha 4 is bounded to 1.0 for blended coverage before soft fade
    // (wall 2 m behind) and preserved for additive intensity.
    for (blend, width, expected) in [
        (GlowBlend::Blended, 0., [1., 0., 0.]),
        (GlowBlend::Blended, 4., [1., 0.5, 0.5]),
        (GlowBlend::Additive, 0., [5., 1., 1.]),
    ] {
        for v in &mut red {
            v.soft_distance = width;
        }
        scene
            .update_effects(
                &d,
                &q,
                &[GlowBatch {
                    blend,
                    ..GlowBatch::new(&red)
                }],
            )
            .unwrap();
        frames.render(&d, &q, &mut scene, camera(Vec3::ZERO, Vec3::NEG_Z));
        let actual = at(&frames.composite(&d, &q), CENTRE);
        assert!(
            near(actual, expected),
            "{blend:?} width={width}: {actual:?}"
        );
    }
}

#[test]
fn equal_depth_orders_sprite_then_glow_in_submission_order_then_mesh() {
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&d, &q);
    square(&d, &q, &mut scene, -4., [-2., 2.], [0., 0., 1., 0.5]);
    batch(
        &d,
        &q,
        &mut scene,
        &white(),
        SpriteBlend::Blended,
        &[Sprite {
            tint: [1., 0., 0., 0.5],
            ..Sprite::new(-4. * Vec3::Z, Vec2::splat(2.))
        }],
    );
    let green = ribbon(-2., 2., -4., [0., 1., 0., 0.5]);
    let yellow = ribbon(-2., 2., -4., [1., 1., 0., 0.5]);
    scene
        .update_effects(&d, &q, &[blended(&green), blended(&yellow)])
        .unwrap();
    let mut frames = Frames::new(&d, &q, settings(settings::Antialiasing::Off));
    frames.render(&d, &q, &mut scene, camera(Vec3::ZERO, Vec3::NEG_Z));
    // Half opacity over black: red/16 + green/8 + yellow/4 + blue/2.
    let actual = at(&frames.composite(&d, &q), CENTRE);
    assert!(near(actual, [0.3125, 0.375, 0.5]), "{actual:?}");
}

#[test]
fn blended_glow_splits_mesh_batches_per_view() {
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let mut s = Scene::new(&d, &q);
    let mut mesh = super::super::composition_tests::square(0., 2.);
    let m = &mut mesh.materials[0];
    m.unlit = true;
    m.double_sided = true;
    m.base = [0., 0., 1., 0.5];
    m.alpha = crate::AlphaMode::Blend {
        receives_screen_space_reflections: false,
        keeps_specular: false,
    };
    let model = s.add_asset(&d, &q, mesh).unwrap().model;
    for z in [-4., -6.] {
        s.add_instance(
            &d,
            &q,
            crate::InstanceState {
                pose: glam::Mat4::from_translation(Vec3::Z * z),
                ..crate::InstanceState::new(model)
            },
            crate::Mobility::Static,
        )
        .unwrap();
    }
    batch(
        &d,
        &q,
        &mut s,
        &white(),
        SpriteBlend::Blended,
        &[Sprite {
            tint: [1., 0., 0., 0.5],
            ..Sprite::new(-7. * Vec3::Z, Vec2::splat(2.))
        }],
    );
    let green = ribbon(-2., 2., -5., [0., 1., 0., 0.5]);
    let yellow = ribbon(-2., 2., -5.5, [1., 1., 0., 0.5]);
    s.update_effects(&d, &q, &[blended(&green), blended(&yellow)])
        .unwrap();
    let mut frames = Frames::new(&d, &q, settings(settings::Antialiasing::Off));
    // Half opacity throughout. Front to back B G Y B R and R B Y G B.
    for (view, expected) in [
        (camera(Vec3::ZERO, Vec3::NEG_Z), [0.15625, 0.375, 0.5625]),
        (camera(-10. * Vec3::Z, Vec3::ZERO), [0.625, 0.1875, 0.28125]),
    ] {
        frames.render(&d, &q, &mut s, view);
        let rgb = at(&frames.composite(&d, &q), CENTRE);
        assert!(near(rgb, expected), "{rgb:?} vs {expected:?}");
        let lists = &mut frames.renderer.view.views;
        assert_eq!(
            test_support::allocations(|| lists.sprites.build(&s, &lists.camera.view, true)),
            0
        );
    }
}

#[test]
fn blended_glow_marks_coverage_without_motion() {
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let mut s = Scene::new(&d, &q);
    square(&d, &q, &mut s, -5., [-4., 4.], [1.; 4]);
    let mut frames = Frames::new(&d, &q, settings(settings::Antialiasing::Taa));
    let view = camera(Vec3::ZERO, Vec3::NEG_Z);
    frames.render(&d, &q, &mut s, view);
    let depth = at(&frames.depth(&d, &q), CENTRE);
    // Half alpha, half of the soft distance in front of the wall.
    for (alpha, width, expected) in [(0.5, 2., [64, 64]), (0., 0., [0, 0]), (1., 0., [230, 255])] {
        let mut v = ribbon(-2., 2., -4., [0., 0., 0., alpha]);
        for vertex in &mut v {
            vertex.soft_distance = width;
        }
        s.update_effects(&d, &q, &[blended(&v)]).unwrap();
        frames.render(&d, &q, &mut s, view);
        for (observed, want) in masks(&frames, &d, &q, CENTRE).into_iter().zip(expected) {
            assert!(observed.abs_diff(want) <= 1, "{observed} vs {want}");
        }
        assert_eq!(at(&frames.depth(&d, &q), CENTRE), depth);
        assert_eq!(at(&frames.motion(&d, &q), CENTRE), [0.; 2]);
    }
}

#[test]
fn glow_shader_scrolls_and_reads_registered_inputs() {
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let mut s = Scene::new(&d, &q);
    let tex = test_support::hdr_texture(&d, &q, [2, 1], &[[1., 0., 0., 1.], [0., 1., 0., 1.]]);
    let id = s
        .add_shader_resource(crate::ShaderResource::Texture2d(tex.texture().clone()))
        .unwrap();
    let shader = s
        .add_glow_shader(
            source("return shader_input_0(vec2u(u32(ctx.uv.x+p.offset+ctx.time)%2u,0u));")
                .with_resources([id]),
        )
        .unwrap();
    let left = ribbon(-2., 0., -4., [1.; 4]);
    let right = ribbon(0., 2., -4., [1.; 4]);
    let mut a = blended(&left);
    let mut b = blended(&right);
    let offsets = [0f32.to_ne_bytes(), 1f32.to_ne_bytes()];
    a.shader = Some(GlowShader {
        shader,
        parameters: &offsets[0],
    });
    b.shader = Some(GlowShader {
        shader,
        parameters: &offsets[1],
    });
    s.update_effects(&d, &q, &[a, b]).unwrap();
    assert!(s.samples_output(tex.texture(), false, std::iter::empty()));
    assert!(s.remove_glow_shader(shader).is_err());
    assert!(s.remove_shader_resource(id).is_err());
    let mut frames = Frames::new(&d, &q, settings(settings::Antialiasing::Off));
    let red = [1., 0., 0.];
    let green = [0., 1., 0.];
    for (time, expected) in [(0., [red, green]), (0.75, [green, red])] {
        let mut input = FrameInput::new(camera(Vec3::ZERO, Vec3::NEG_Z));
        input.elapsed_seconds = time;
        frames.render_input(&d, &q, &mut s, input);
        let rgb = frames.composite(&d, &q);
        for (x, want) in [18., 46.].into_iter().zip(expected) {
            let actual = at(&rgb, Vec2::new(x, 32.));
            assert!(near(actual, want), "{time} {x}: {actual:?}");
        }
    }
    let other = test_support::field_buffers(&d, &mut s)[0];
    assert!(s.set_glow_shader_resources(shader, &[other]).is_err());
    assert!(s.samples_output(tex.texture(), false, std::iter::empty()));
    s.update_effects(&d, &q, &[]).unwrap();
    assert!(!s.samples_output(tex.texture(), false, std::iter::empty()));
    assert!(s.remove_shader_resource(id).is_err());
    s.remove_glow_shader(shader).unwrap();
    s.remove_shader_resource(id).unwrap();
}

#[test]
fn glow_samples_recreated_ocean_under_the_same_handle() {
    use settings::OceanQuality::{Low, Off};
    let Some((instance, d, q)) = test_support::counted_device() else {
        return;
    };
    let mut scene = Scene::new(&d, &q);
    let ocean = scene.add_ocean(crate::Ocean::default()).unwrap();
    let shader = scene
        .add_glow_shader(
            source(
                "let wave=shader_input_0(vec3f(0.,-1.,0.),0.);
         return vec4f(abs(wave.displacement),1.);",
            )
            .with_resources([ocean]),
        )
        .unwrap();
    let vertices = ribbon(-2., 2., -4., [1.; 4]);
    scene
        .update_effects(
            &d,
            &q,
            &[GlowBatch {
                shader: Some(GlowShader {
                    shader,
                    parameters: &[0; 4],
                }),
                ..blended(&vertices)
            }],
        )
        .unwrap();
    let mut frames = Frames::new(&d, &q, settings(settings::Antialiasing::Off));
    let mut draw = |scene: &mut Scene, level| {
        frames.settings.ocean = level;
        frames.render(&d, &q, scene, camera(Vec3::ZERO, Vec3::NEG_Z));
        at(&frames.composite(&d, &q), CENTRE)
    };
    let buffers = || {
        instance
            .generate_report()
            .unwrap()
            .hub_report()
            .buffers
            .num_allocated
    };
    draw(&mut scene, Off);
    let flat = buffers();
    let waves = draw(&mut scene, Low);
    assert!(waves.iter().any(|&v| v > 0.), "{waves:?}");
    assert_eq!(draw(&mut scene, Off), [0.; 3]);
    assert_eq!(buffers(), flat, "retired ocean surface still bound");
    scene
        .set_ocean(
            ocean,
            crate::Ocean {
                height: 0.,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        draw(&mut scene, Low),
        [0.; 3],
        "old waves under a reused ID"
    );
}

#[test]
fn glow_cannot_sample_diagnostic_attachments() {
    use crate::diagnostics::DiagnosticTarget;
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&d, &q);
    let mut frames = Frames::new(&d, &q, settings(settings::Antialiasing::Taa));
    let vertices = ribbon(-2., 2., -4., [1.; 4]);
    let view = camera(Vec3::ZERO, Vec3::NEG_Z);
    scene.update_effects(&d, &q, &[blended(&vertices)]).unwrap();
    frames.render(&d, &q, &mut scene, view);
    for target in [
        DiagnosticTarget::Composite,
        DiagnosticTarget::TemporalComposition,
    ] {
        let texture = frames
            .renderer
            .view
            .diagnostic_target(target)
            .unwrap()
            .texture()
            .clone();
        let id = scene
            .add_shader_resource(crate::ShaderResource::Texture2d(texture))
            .unwrap();
        let shader = scene
            .add_glow_shader(source("return shader_input_0(vec2u());").with_resources([id]))
            .unwrap();
        scene
            .update_effects(
                &d,
                &q,
                &[GlowBatch {
                    shader: Some(GlowShader {
                        shader,
                        parameters: &[0; 4],
                    }),
                    ..blended(&vertices)
                }],
            )
            .unwrap();
        let refusal = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            frames.render(&d, &q, &mut scene, view);
        }))
        .expect_err("sampling the active attachment");
        let message = refusal
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| refusal.downcast_ref::<String>().map(String::as_str));
        assert!(
            message
                .is_some_and(|s| s.contains("Diagnostic attachment aliases a live shader input"))
        );
    }
}

#[test]
fn glow_shader_rejects_invalid_submissions_atomically() {
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let mut s = Scene::new(&d, &q);
    let stale = s.add_glow_shader(source("return c;")).unwrap();
    s.remove_glow_shader(stale).unwrap();
    let shader = s
        // Runtime bit patterns prevent WGSL constant folding. NaN and infinity
        // must disappear independently while the valid red channel survives.
        .add_glow_shader(source(
            "let bits=0x7f800000u | u32(ctx.pixel.x);
             let inf=bits&0x7f800000u;
             return vec4f(p.offset,bitcast<f32>(bits),bitcast<f32>(inf),2.);",
        ))
        .unwrap();
    let vertices = ribbon(-2., 2., -4., [0., 0., 0., 1.]);
    let valid = GlowBatch {
        shader: Some(GlowShader {
            shader,
            parameters: &0.75f32.to_ne_bytes(),
        }),
        ..blended(&vertices)
    };
    s.update_effects(&d, &q, &[valid]).unwrap();
    let mut frames = Frames::new(&d, &q, settings(settings::Antialiasing::Off));
    let view = camera(Vec3::ZERO, Vec3::NEG_Z);
    frames.render(&d, &q, &mut s, view);
    let before = frames.composite(&d, &q);
    assert!(near(at(&before, CENTRE), [0.75, 0., 0.]));
    for bad in [
        "discard;",
        "loop {}",
        "return vec4f(view.eye,1.);",
        "return c.xy;",
        "if ctx.uv.x>0. {return dpdx(c);} return c;",
    ] {
        assert!(s.add_glow_shader(source(bad)).is_err(), "{bad}");
    }
    let tex = test_support::hdr_texture(&d, &q, [1, 1], &[[1.; 4]]);
    let id = s
        .add_shader_resource(crate::ShaderResource::Texture2d(tex.texture().clone()))
        .unwrap();
    let n = d.limits().max_sampled_textures_per_shader_stage as usize;
    let mut body = String::from("var result=c;");
    for i in 0..n {
        body.push_str(&format!("result+=shader_input_{i}(vec2u());"));
    }
    body.push_str("return result;");
    assert!(matches!(
        s.add_glow_shader(source(&body).with_resources(vec![id; n])),
        Err(crate::SceneError::Shader(
            crate::shader::ShaderError::Limit { .. }
        ))
    ));
    let mut bad = vertices;
    bad[2].uv[1] = f32::NAN;
    let mut kinds = vertices;
    kinds[1].kind = crate::effects::GlowKind::Tapered {
        profile: Default::default(),
    };
    let mut mixed = vertices;
    mixed[0].soft_distance = 1.;
    // A partial prefix upload would erase the right half or dim the red.
    let left = ribbon(-2., 0., -4., [1.; 4]);
    let replacement = GlowBatch {
        shader: Some(GlowShader {
            shader,
            parameters: &0.25f32.to_ne_bytes(),
        }),
        ..blended(&left)
    };
    for b in [
        blended(&vertices[..2]),
        blended(&bad),
        blended(&mixed),
        blended(&kinds),
        GlowBatch {
            shader: Some(GlowShader {
                shader: stale,
                parameters: &[0; 4],
            }),
            ..valid
        },
        GlowBatch {
            shader: Some(GlowShader {
                shader,
                parameters: &[0; 3],
            }),
            ..valid
        },
    ] {
        assert!(s.update_effects(&d, &q, &[replacement, b]).is_err());
    }
    frames.render(&d, &q, &mut s, view);
    assert_eq!(frames.composite(&d, &q), before);
}

#[test]
fn glow_coverage_controls_displaced_reflector_depth() {
    let Some((d, q)) = test_support::device() else {
        return;
    };
    let mut scene = Scene::new(&d, &q);
    let view = camera(Vec3::ZERO, Vec3::NEG_Z);
    let input = FrameInput::new(view);
    let settings = settings(settings::Antialiasing::Off);
    let mut renderer = TestRenderer::for_test(&d, &q, SIZE, &settings);
    let capture = |r: &mut TestRenderer, s: &mut Scene| {
        let probe = r
            .capture_specular_probe(&d, &q, s, &input, &settings, Vec3::ZERO, 128)
            .unwrap();
        let crate::SpecularProbeTexels::Rgba16Float(texels) = probe.texels else {
            unreachable!()
        };
        texels
    };
    let reference = capture(&mut renderer, &mut scene);
    let shader = scene
        .add_glow_shader(source(
            "return vec4f(c.rgb,select(0.,c.a,ctx.uv.x>p.offset));",
        ))
        .unwrap();
    let v = ribbon(-2., 2., -4., [1.; 4]);
    scene
        .update_effects(
            &d,
            &q,
            &[GlowBatch {
                shader: Some(GlowShader {
                    shader,
                    parameters: &0.5f32.to_ne_bytes(),
                }),
                ..blended(&v)
            }],
        )
        .unwrap();
    assert_eq!(capture(&mut renderer, &mut scene), reference);
    let reflector = scene
        .add_planar_reflector(crate::PlanarReflector::new(-Vec3::Z, Vec3::Z))
        .unwrap();
    let prepared = renderer.prepare_test_frame(&d, &q, &mut scene, &input, &settings);
    let plane = glam::Vec4::new(0., 0., 1., 1.);
    renderer.view.views.reflected = Some(crate::view::Reflected {
        reflector,
        clip: plane,
        plane,
        crest: 0.1,
    });
    let mut encoder = d.create_command_encoder(&Default::default());
    let depth = renderer.targets().depth.clone();
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &depth,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0.01),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    renderer.encode_test_receivers(&d, &q, &mut encoder, &scene, &prepared, None);
    q.submit([encoder.finish()]);
    let result = test_support::read(&d, &q, depth.texture(), 4);
    // Reversed Z with near=0.1. Behind the hole is 10 m, solid ribbon at 4 m.
    for (x, expected) in [(18, 0.01), (46, 0.025)] {
        let start = 4 * (32 * 64 + x);
        let actual = f32::from_le_bytes(result[start..start + 4].try_into().unwrap());
        assert!((actual - expected).abs() < 1e-6, "{x}: {actual}");
    }
    // Negative v with large taper stays finite (clamped to v = 0) and writes
    // depth, while negative alpha has zero coverage and writes no depth.
    let mut clamped = ribbon(-2., 2., -4., [1.; 4]);
    for v in &mut clamped {
        v.uv[1] = -1.;
        v.kind = crate::effects::GlowKind::Tapered {
            profile: crate::effects::GlowProfile {
                taper: 200.,
                ripple_amplitude: 0.,
                ripple_frequency: [0.; 2],
            },
        };
    }
    let mut underflow = ribbon(-2., 2., -4., [1.; 4]);
    for v in &mut underflow {
        v.uv[1] = 2f32.powi(-26);
        v.kind = crate::effects::GlowKind::Tapered {
            profile: crate::effects::GlowProfile {
                taper: 2f32.powi(33),
                ripple_amplitude: 0.,
                ripple_frequency: [0.; 2],
            },
        };
    }
    let negative = ribbon(-2., 2., -4., [1., 1., 1., -1.]);
    for (label, batch, expected) in [
        ("clamped taper", blended(&clamped), 0.025f32),
        ("tiny-v underflow", blended(&underflow), 0.01),
        ("negative alpha", blended(&negative), 0.01),
    ] {
        scene.update_effects(&d, &q, &[batch]).unwrap();
        let prepared = renderer.prepare_test_frame(&d, &q, &mut scene, &input, &settings);
        renderer.view.views.reflected = Some(crate::view::Reflected {
            reflector,
            clip: plane,
            plane,
            crest: 0.1,
        });
        let mut encoder = d.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.01),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        renderer.encode_test_receivers(&d, &q, &mut encoder, &scene, &prepared, None);
        q.submit([encoder.finish()]);
        let result = test_support::read(&d, &q, depth.texture(), 4);
        let start = 4 * (32 * 64 + 32);
        let actual = f32::from_le_bytes(result[start..start + 4].try_into().unwrap());
        assert!((actual - expected).abs() < 1e-6, "{label} depth: {actual}");
    }
}
