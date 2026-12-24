//! Camera-only ink after AO. Use the same set order and GreaterEqual/Equal
//! tie rule for the constrained replay as the opaque prepass.
use super::{FrameContext, GeometryPass, attachment};
pub(crate) fn encode(ctx: &mut FrameContext<'_>) {
    if !ctx.views.camera.list.has_outlines(ctx.scene) {
        return;
    }
    use GeometryPass::*;
    let t = ctx.targets;
    let layout = t.gbuffer();
    let source = || layout.source_id.then(|| attachment(&t.source_id)).flatten();
    let anisotropy = || {
        layout
            .anisotropy
            .then(|| attachment(&t.anisotropy))
            .flatten()
    };
    let inline = ctx.pipelines.anisotropy_inline && layout.anisotropy;
    let fused = ctx.pipelines.fused_fits(layout);
    let mut draw = |kind, colors: &mut [Option<wgpu::RenderPassColorAttachment<'_>>]| {
        for c in colors.iter_mut().flatten() {
            c.ops.load = wgpu::LoadOp::Load;
        }
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("material outline"),
            color_attachments: colors,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &t.depth,
                depth_ops: crate::view::pipelines::depth(kind)
                    .0
                    .then_some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                stencil_ops: None,
            }),
            timestamp_writes: ctx.timing.and_then(|t| t.render_pass("material outline")),
            ..Default::default()
        });
        pass.set_bind_group(0, ctx.bindings.camera_lit(), &[]);
        ctx.views
            .camera
            .list
            .draw_materials(ctx.scene, ctx.pipelines, &mut pass, kind, &|id| {
                ctx.scene.outlines.groups.contains_key(&id)
            });
    };
    if fused {
        draw(
            OutlineFused(layout, ctx.effective.deferred_gi),
            &mut [
                attachment(&t.normal),
                attachment(&t.material),
                attachment(&t.motion),
                attachment(&t.f0),
                attachment(&t.color),
                attachment(&t.ambient),
                source(),
                anisotropy(),
            ],
        );
    } else {
        let mut colors = [
            attachment(&t.normal),
            attachment(&t.material),
            attachment(&t.motion),
            attachment(&t.f0),
            anisotropy(),
        ];
        draw(
            OutlineStable {
                coated: layout.coated,
                anisotropy: inline,
            },
            &mut colors[..if inline { 5 } else { 4 }],
        );
        if layout.anisotropy && !inline {
            draw(OutlineAnisotropy, &mut [anisotropy()]);
        }
        draw(
            OutlineColor {
                deferred_gi: ctx.effective.deferred_gi,
                source_id: layout.source_id,
            },
            &mut [
                attachment(&t.color),
                attachment(&t.ambient),
                attachment(&t.motion),
                source(),
            ],
        );
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use crate::{
        Camera, FrameInput, MaterialOutline, Scene,
        renderer::test_frame::TestRenderer,
        settings::{AmbientOcclusionQuality, Antialiasing, Settings},
        test_support as ts,
    };
    use glam::{Mat4, Vec3, camera};
    #[test]
    fn extreme_clamps_keep_clip_offsets_and_motion_inputs_finite() {
        let Some((device, queue)) = ts::device() else {
            return;
        };
        let scene = Scene::new(&device, &queue);
        // A 1e38-pixel offset at w=100 in a 16-pixel view needs 1.25e39
        // clip units. Also exercise an unclamped product and addition
        // at the largest possible starting coordinate.
        let cases = [[100f32, 1e38, 1e38, 1.], [1., 0., f32::MAX, f32::MAX]];
        let observe = r#"
@group(0) @binding(3) var<storage,read> cases:array<vec4f>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4f>;
@compute @workgroup_size(1) fn observe(@builtin(global_invocation_id) id:vec3u) {
 let v=cases[id.x];
 let delta=outline_project(vec4f(0.,0.,0.,v.x),vec4f(1.,0.,0.,0.),vec2f(16.),v.w,v.yz);
 let previous=outline_add(vec2f(v.z,0.),delta);
 let motion=gbuffer_encode_motion(vec4f(0.,0.,0.,1.),vec4f(previous,0.,v.x));
 result[id.x]=vec4f(delta.x,previous.x,motion);
}
"#;
        let out = ts::observe_surface(
            &device,
            &queue,
            &scene,
            bytemuck::cast_slice(&cases),
            &format!(
                "{}\n{observe}",
                crate::shading::material_outline::PROJECTION.source
            ),
            2,
            2,
        );
        for [dx, x, mx, my] in out {
            assert!(dx.is_finite() && dx > 100. && x.is_finite() && x > 0.);
            // Motion from far off the right edge saturates toward the left.
            assert!((mx + 2.).abs() < 1e-5 && my == 0.);
        }
    }

    #[test]
    fn ink_does_not_extend_casters_or_portable_ray_hits() {
        let Some((device, queue)) = ts::device() else {
            return;
        };
        let mut scene = Scene::new(&device, &queue);
        let mut cube = ts::cube();
        cube.materials[0].outline = Some(MaterialOutline {
            min_pixels: 8.,
            max_pixels: 8.,
            ..Default::default()
        });
        let (ids, _) = ts::add_static(&device, &queue, &mut scene, cube);
        let settings = Settings::default();
        let mut renderer = TestRenderer::for_test(&device, &queue, [32; 2], &settings);
        let mut input = FrameInput::new(Camera {
            eye: Vec3::Z * 2.,
            view: Mat4::from_translation(-2. * Vec3::Z),
            projection: crate::perspective(1., 1., 0.1),
        });
        input.directional_lights[0] = Some(crate::DirectionalLight {
            direction: Vec3::NEG_Z,
            shadow: None,
            ..Default::default()
        });
        let shadow = crate::view::targets::target(
            &device,
            "ink shadow",
            [32; 2],
            crate::shading::gbuffer::DEPTH,
        );
        let mut cast = |scene: &mut Scene| {
            let frame = renderer.prepare_test_frame(&device, &queue, scene, &input, &settings);
            renderer.set_test_cascade((&device, &queue), scene, &frame, Mat4::IDENTITY);
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.encode_test_shadows(
                &device,
                &queue,
                &mut encoder,
                scene,
                &frame,
                Some(&shadow),
            );
            queue.submit([encoder.finish()]);
            ts::read(&device, &queue, shadow.texture(), 4)
        };
        let outlined = cast(&mut scene);
        let mut m = scene.material(ids.materials[0]).unwrap();
        let ink = m.outline.take();
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        let base = cast(&mut scene);
        let at = |x: usize| {
            let i = (16 * 32 + x) * 4;
            f32::from_le_bytes(base[i..i + 4].try_into().unwrap())
        };
        assert!(at(16) > 0. && at(26) == 0.);
        assert_eq!(base, outlined);
        m.outline = ink;
        scene.set_material(&queue, ids.materials[0], m).unwrap();
        let hits = ts::observe_ray_hits(
            &device,
            &queue,
            &mut renderer,
            &mut scene,
            &input,
            &settings,
            r#"
 @group(3) @binding(0) var<storage,read_write> output:array<vec4<f32>>;
 fn blocked(x:f32)->f32{
 return select(1.,0.,scene_segment_visible(vec3(x,0.,2.),vec3(0.,0.,-1.),0.,4.,SCENE_SIDES_SHADOW));
 }
 @compute @workgroup_size(1) fn observe(){output[0]=vec4(blocked(0.),blocked(0.65),0.,0.);}
 "#,
            1,
        );
        assert_eq!(&hits[0][..2], &[1., 0.]);
    }

    #[test]
    fn back_face_depth_ink_and_identity_on_both_attachment_budgets() {
        let Some(adapter) = ts::adapter() else { return };
        for budget in [32, adapter.limits().max_color_attachment_bytes_per_sample] {
            let (device, queue) = super::super::tests::device_at_budget(&adapter, budget);
            let mut scene = Scene::new(&device, &queue);
            let mut cube = ts::cube();
            cube.materials[0].outline = Some(MaterialOutline {
                color: [2., 0., 1.],
                min_pixels: 8.,
                max_pixels: 8.,
                ..Default::default()
            });
            cube.materials[0].double_sided = true;
            cube.materials[0].anisotropy_strength = 0.5;
            for v in &mut cube.meshes[0].vertices {
                v.tangent = Vec3::from(v.normal)
                    .any_orthonormal_vector()
                    .extend(1.)
                    .to_array();
            }
            let mut rival = cube.clone();
            rival.materials[0].outline.as_mut().unwrap().color = [0., 3., 0.];
            let (ids, id) = ts::add_static(&device, &queue, &mut scene, cube);
            scene
                .set_instance(
                    &queue,
                    id,
                    crate::InstanceState {
                        pose: Mat4::from_scale(Vec3::new(-1., 1., 1.)),
                        ..crate::InstanceState::new(ids.model)
                    },
                )
                .unwrap();
            let settings = Settings {
                antialiasing: Antialiasing::Off,
                ambient_occlusion: AmbientOcclusionQuality::Medium,
                atmosphere: false,
                diagnostics: crate::settings::Diagnostics {
                    capture_source_id: true,
                    ..Default::default()
                },
                ..Default::default()
            };
            let mut renderer = TestRenderer::for_test(&device, &queue, [64; 2], &settings);
            let eye = Vec3::Z * 2.;
            scene.set_instance_effect_mask(id, 173).unwrap();
            let mut input = FrameInput::new(Camera {
                eye,
                view: Mat4::from_translation(-eye),
                projection: camera::rh::proj::directx::orthographic(-2., 2., -2., 2., 10., 0.1),
            });
            input.hdr_effect = Some(ts::test_effect(&mut scene, [1.; 3]));
            let render = |renderer: &mut TestRenderer, scene: &mut Scene, input: &FrameInput| {
                let mut frame =
                    renderer.prepare_test_frame(&device, &queue, scene, input, &settings);
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.encode_test_opaque(
                    &device,
                    &queue,
                    &mut encoder,
                    scene,
                    &mut frame,
                    false,
                );
                queue.submit([encoder.finish()]);
                renderer
                    .view
                    .diagnostic_target(crate::diagnostics::DiagnosticTarget::AmbientOcclusion)
                    .map(|ao| ts::read(&device, &queue, ao.texture(), 4))
            };
            render(&mut renderer, &mut scene, &input);
            let t = renderer.targets();
            let read = |v: &wgpu::TextureView| {
                let tex = v.texture();
                ts::read(
                    &device,
                    &queue,
                    tex,
                    tex.format().block_copy_size(None).unwrap(),
                )
            };
            // 16 pixels/metre. The cube ends at x=40, the welded diagonal
            // adds 8/sqrt(2) pixels. The back plane is 2.5 metres from the eye.
            let i = 32 * 64 + 43;
            let color = read(&t.color);
            let red = |x: usize| ts::half(&color[(32 * 64 + x) * 8..]);
            assert_eq!(red(43), 2., "budget {budget}");
            assert_eq!(red(45), 2.);
            assert_ne!(red(46), 2.);
            assert_ne!(red(39), 2.);
            let depth = read(&t.depth);
            let z = f32::from_le_bytes(depth[4 * i..4 * i + 4].try_into().unwrap());
            assert!((z - 7.5 / 9.9).abs() < 1e-5, "{z}");
            assert_eq!(&read(&t.f0)[4 * i..4 * i + 4], &[0; 4]);
            let ambient = read(&t.ambient);
            let stride = ambient.len() / 4096;
            assert!(
                ambient[i * stride..(i + 1) * stride]
                    .iter()
                    .all(|&v| v == 0)
            );
            let normal = read(&t.normal);
            let motion = read(&t.motion);
            for c in [0, 2] {
                assert!(ts::half(&normal[i * 8 + c..]).abs() < 0.001);
                assert_eq!(ts::half(&motion[i * 8 + c..]), 0.);
            }
            // Valid motion alpha carries 1 + the winning object's effect mask.
            assert_eq!(ts::half(&motion[i * 8 + 6..]), 174.);
            let anisotropy = read(&t.anisotropy);
            assert_eq!(
                [0, 2, 4, 6].map(|c| ts::half(&anisotropy[i * 8 + c..])),
                [0., 0., 0., 1.]
            );
            let source = read(&t.source_id);
            let word =
                |offset: usize| u32::from_le_bytes(source[offset..offset + 4].try_into().unwrap());
            assert_eq!(word(i * 8), 1);
            let start = scene.drawn_model(ids.model).ray_meshes[0].indices;
            assert!([start + 24, start + 27].contains(&word(i * 8 + 4)));
            let mut perspective = input;
            perspective.camera.projection = crate::perspective(1., 1., 0.1);
            let ao = render(&mut renderer, &mut scene, &perspective).unwrap();
            let mut m = scene.material(ids.materials[0]).unwrap();
            let ink = m.outline.take();
            scene.set_material(&queue, ids.materials[0], m).unwrap();
            assert!(scene.outlines.groups.is_empty());
            assert_eq!(
                ao,
                render(&mut renderer, &mut scene, &perspective).unwrap(),
                "ink changed AO"
            );
            // Exactly coincident back planes: the later set wins on Equal
            // replay as on GreaterEqual. Colour, identity and mask must agree.
            m.outline = ink;
            scene.set_material(&queue, ids.materials[0], m).unwrap();
            let (other, instance) = ts::add_static(&device, &queue, &mut scene, rival);
            scene
                .set_instance(
                    &queue,
                    instance,
                    crate::InstanceState {
                        pose: Mat4::from_scale(Vec3::new(-1., 1., 1.)),
                        ..crate::InstanceState::new(other.model)
                    },
                )
                .unwrap();
            scene.set_instance_effect_mask(instance, 37).unwrap();
            render(&mut renderer, &mut scene, &input);
            let t = renderer.targets();
            let color = read(&t.color);
            assert_eq!(
                [0, 2, 4].map(|c| ts::half(&color[i * 8 + c..])),
                [0., 3., 0.],
                "budget {budget}"
            );
            let source = read(&t.source_id);
            assert_eq!(
                u32::from_le_bytes(source[i * 8..i * 8 + 4].try_into().unwrap()),
                2
            );
            assert_eq!(ts::half(&read(&t.motion)[i * 8 + 6..]), 38.);
        }
    }
}
