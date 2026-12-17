use super::*;

// The camera looks along a mirror at y=-1. Its reflected centre-column
// rays at about 11 degrees above horizontal meet the bright panel at z=-12.
// Leaving the mirror's ray surface above its raster surface would intercept
// those rays on the way out.
fn grazing(gpu: Gpu, hardware: bool) {
    let make = |displaced: bool| {
        let mut rig = Rig::new(&gpu, LENS, Antialiasing::Off, 0.);
        let settings = &mut rig.views[0].settings;
        settings.hardware_ray_tracing = hardware;
        settings.screen_space_reflections = ScreenSpaceReflections::Full;
        settings.world_space_reflections = WorldSpaceReflections::All;
        let points = [[-8., 0., 0.], [8., 0., 0.], [8., 32., 0.], [-8., 32., 0.]];
        let rest = points.map(|[x, y, _]| [x, y, 0.25]);
        let (id, material) = install_mesh(
            &mut rig,
            if displaced { &rest } else { &points },
            vec![0, 1, 2, 0, 2, 3],
            Material {
                base: [1.; 4],
                metallic: 1.,
                roughness: 0.045,
                double_sided: true,
                ..Default::default()
            },
            displaced,
        );
        let mut state = *rig.scene.instance(id).unwrap();
        state.pose = Mat4::from_translation(-Vec3::Y)
            * Mat4::from_rotation_x(-std::f32::consts::FRAC_PI_2)
            * Mat4::from_scale(Vec3::new(-2., 0.5, 1.5));
        rig.scene.set_instance(&gpu.queue, id, state).unwrap();
        if displaced {
            let shader = rig.scene.add_shader(sgl_3d::ShaderSource {
                label: "mirror displacement".into(),
                wgsl: r#"
struct ShaderParams { unused:vec4f }
fn material_vertex(v:MaterialVertex,ctx:VertexContext,p:ShaderParams)->MaterialVertex {
 var out=v;
 out.position.z-=0.25;
 return out;
}
fn material_surface(s:MaterialSurface,ctx:SurfaceContext,p:ShaderParams)->MaterialSurface {return s;}
"#.into(),
            }).unwrap();
            let mut values = rig.scene.material(material).unwrap();
            values.shader = Some(sgl_3d::MaterialShader {
                shader,
                displacement_bound: 0.25,
            });
            rig.scene
                .set_material(&gpu.queue, material, values)
                .unwrap();
            rig.scene
                .set_instance_ray_positions(id, Some(points.into()))
                .unwrap();
        }
        let target = install(
            &mut rig,
            &[
                [-6., 0., -12.],
                [6., 0., -12.],
                [6., 2., -12.],
                [-6., 2., -12.],
            ],
            vec![0, 1, 2, 0, 2, 3],
            Material {
                unlit: true,
                base: [6., 6., 6., 1.],
                ..Default::default()
            },
            false,
        );
        let mut state = *rig.scene.instance(target).unwrap();
        state.visible = false;
        rig.scene.set_instance(&gpu.queue, target, state).unwrap();
        (rig, id)
    };
    let (mut reference, _) = make(false);
    let (mut actual, id) = make(true);
    let expected = frame(&mut reference);
    let image = frame(&mut actual);
    assert!(
        expected.value([48, 65]) > 0.5,
        "{}",
        expected.value([48, 65])
    );
    assert_eq!(
        actual.scene.ray_displacement(id).unwrap(),
        RayDisplacement::Active
    );
    assert_eq!(
        actual
            .renderer
            .ray_tracing_in_effect(&actual.views[0].settings, &actual.scene),
        hardware
    );
    same(&image, &expected);

    // Keep exactly the same raster surface. With the ray surface left
    // above it, outgoing rays cross the diagonal into the other triangle.
    actual.scene.set_instance_ray_positions(id, None).unwrap();
    let rest = frame(&mut actual);
    assert!(
        expected
            .texels
            .iter()
            .zip(&rest.texels)
            .any(|(lit, blocked)| lit[0] - blocked[0] > 0.5),
        "the rest surface did not obstruct the reflected panel"
    );
}

#[test]
fn portable_grazing_displaced_receiver() {
    if let Some(gpu) = rig::gpu() {
        grazing(gpu, false)
    }
}

#[test]
fn hardware_grazing_displaced_receiver() {
    if let Some(gpu) = hardware() {
        grazing(gpu, true)
    }
}
