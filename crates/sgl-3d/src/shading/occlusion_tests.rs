//! Occluded diffuse light's multi-bounce (occlusion.wgsl's
//! occlusion_diffuse and occlusion_albedo, D-110) and the split of the
//! ambient light that carries its albedo to source completion (gbuffer.wgsl's
//! gbuffer_encode_ambient_split). Each observes the production functions on
//! the GPU.
use super::lighting_model_tests::{Layered, observe_lit};
use crate::{Scene, test_support};
use glam::DVec3;

/// The `outputs` rows `body`, the statements of one invocation over the
/// surface library, writes to `result`, reading `cases`.
fn observe(cases: &[[f32; 4]], body: &str, outputs: usize) -> Option<Vec<[f32; 4]>> {
    let (device, queue) = test_support::device()?;
    let scene = Scene::new(&device, &queue);
    let observation = format!(
        r#"
@group(0) @binding(3) var<storage,read> cases:array<vec4<f32>>;
@group(0) @binding(4) var<storage,read_write> result:array<vec4<f32>>;
const CASES:u32={}u;
@compute @workgroup_size(1) fn observe() {{
{body}
}}
"#,
        cases.len()
    );
    Some(test_support::observe_surface(
        &device,
        &queue,
        &scene,
        bytemuck::cast_slice(cases),
        &observation,
        1,
        outputs,
    ))
}

// Plausible defects: the multi-bounce left off diffuse light or evaluated
// on another albedo or channel; its fit mistyped; a result below the
// visibility (the fit dips under it on dark surfaces) or above 1 (it passes
// 1 by 7e-5 at visibility 0.9999 on white); an unoccluded surface changed;
// or a negative no-bounce albedo bounced all the same. The oracle is the fit Jimenez et al. publish (2016,
// "Practical Real-Time Strategies for Accurate Indirect Occlusion"), each
// value worked by hand: ((v a + b) v + c) v with a = 2.0404 ρ − 0.3324,
// b = −4.7951 ρ + 0.6417, c = 2.7552 ρ + 0.6903, never under v. The bound is
// f32 rounding.
#[test]
fn occluded_diffuse_light_bounces_by_gtao_s_fit() {
    // (visibility, albedo), and what gets through each channel.
    let cases = [
        ([0.5, 0.8, 0.5, 0.2], [0.811_125, 0.680_962_5, 0.5508]),
        ([0.25, 0.9, 0.9, 0.9], [0.586_376_25; 3]),
        ([0.75, 0.6, 0.6, 0.6], [0.876_42; 3]),
        ([0.1, 1., 1., 1.], [0.304_724; 3]),
        // The fit's 0.4857 lies under the visibility.
        ([0.5, 0., 0., 0.], [0.5; 3]),
        // The fit's 1.00007 lies over 1.
        ([0.9999, 1., 1., 1.], [1.; 3]),
        ([1., 0.3, 0.6, 0.9], [1.; 3]),
        // Negative sentinel albedo: no multi-bounce.
        ([0.5, -1., -1., -1.], [0.5; 3]),
    ];
    let inputs: Vec<[f32; 4]> = cases.iter().map(|(input, _)| *input).collect();
    let Some(rows) = observe(
        &inputs,
        r#" for (var i=0u;i<CASES;i++) {
  result[i]=vec4(occlusion_diffuse(cases[i].x,cases[i].yzw),0.);
 }"#,
        cases.len(),
    ) else {
        return;
    };
    for ((input, expected), row) in cases.iter().zip(&rows) {
        for channel in 0..3 {
            assert!(
                (row[channel] - expected[channel]).abs() <= 2e-6,
                "visibility {} on albedo {:?}: channel {channel} lets {} through, the fit {}",
                input[0],
                &input[1..],
                row[channel],
                expected[channel]
            );
        }
    }
}

// Plausible defects: a view that occludes by its material's occlusion alone
// (a probe capture, a blended surface) left without the multi-bounce the
// camera's opaque surfaces take in source completion, or bouncing on its
// base colour where the surface is a metal, which diffuses nothing. The
// oracle is Filament's rule (D-110): diffuse indirect light is scaled by
// the multi-bounce of the visibility on the diffuse colour, base × (1 −
// metallic), channel by channel. A Lambertian surface in a uniform
// environment reflects diffuse light alone, so at material occlusion 0.5 a
// base of (0.8, 0.5, 0.2) keeps (0.811125, 0.6809625, 0.5508) of what it
// reflects unoccluded, by hand as above. The bound is f32 rounding.
#[test]
fn a_material_s_occlusion_bounces_on_its_diffuse_colour() {
    let case = |occlusion| Layered {
        view: DVec3::new(0.6, 0., 0.8),
        base: [0.8, 0.5, 0.2],
        dielectric_f0: 0.,
        occlusion,
        ..Layered::default()
    };
    let Some(observed) = observe_lit(&[case(1.), case(0.5)]) else {
        return;
    };
    let (open, occluded) = (observed[0][2], observed[1][2]);
    assert!(open.min_element() > 0.1, "{open:?}");
    let kept = occluded / open;
    let fit = DVec3::new(0.811_125, 0.680_962_5, 0.5508);
    assert!(
        (kept - fit).abs().max_element() <= 1e-5,
        "at material occlusion 0.5 it keeps {kept:?}, the fit {fit:?}"
    );
}

// Plausible defects: the one albedo source completion bounces on taken
// without regard to the light (the base colour's luminance under a red
// light bounces a red surface as a dark one), or by a mean that changes
// how much light gets through. The oracles: by hand, an albedo of (0.9,
// 0.5, 0.1) has Rec. 709 luminance 0.55616, which stands for it under no
// light and under white light is weighted again by the albedo, and under
// light in one channel it is that channel's albedo; and the equivalence the
// function states: where every channel's fit exceeds the visibility, the
// light let through on the one albedo has the luminance of the light let
// through channel by channel.
#[test]
fn one_albedo_stands_for_a_colour_in_its_light() {
    let Some(rows) = observe(
        &[[0.; 4]],
        r#" let albedo=vec3(.9,.5,.1);
 result[0]=vec4(occlusion_albedo(albedo,vec3(0.)),occlusion_albedo(albedo,vec3(0.,2.,0.)),occlusion_albedo(albedo,vec3(3.,0.,0.)),occlusion_albedo(albedo,vec3(0.,0.,.5)));
 let colour=vec3(.9,.5,.3);
 let light=vec3(1.,.8,.6)*colour;
 let one=occlusion_albedo(colour,light);
 result[1]=vec4(luminance(light*occlusion_diffuse(.5,vec3(one))),luminance(light*occlusion_diffuse(.5,colour)),one,0.);"#,
        2,
    ) else {
        return;
    };
    let by_hand = [0.556_16, 0.5, 0.9, 0.1];
    for (observed, expected) in rows[0].iter().zip(by_hand) {
        assert!(
            (observed - expected).abs() <= 1e-6,
            "the albedo under no light, green, red and blue light: {:?}, by hand {by_hand:?}",
            rows[0]
        );
    }
    let [one, each, albedo, _] = rows[1];
    assert!(each > 0.3, "{:?}", rows[1]);
    assert!(
        (one - each).abs() <= 1e-6 * each,
        "the light through on the one albedo {albedo} has luminance {one}, channel by channel {each}"
    );
}

/// The shares and albedo rows of the split's fixture: every share step
/// across, and down it no albedo then every albedo step.
const SPLIT_SIZE: [u32; 2] = [480, 64];

// Plausible defects: lit colour's alpha, a half float, losing the split or sky
// visibility it holds on the way to source completion and composition: a code
// that is a subnormal half float, which a device may flush to zero, or an
// infinity or NaN, which reads back as anything; two codes that are one half
// float; the share, the albedo and the sky visibility exchanged or read at
// another scale; or no albedo read as albedo 0. The oracle is the round trip
// through a real RGBA16F target: every share in 23rds (24 steps) with every
// albedo in 18ths and with none (20 states) and every sky visibility in 63rds
// (64 steps), all 30,720 finite normal positive half floats, written by lit
// shading's encoder into a target of lit colour's format and read by
// completion's decoder (with zero in the ambient texel's unused alpha), is the
// share, albedo and sky visibility given, to f32 rounding; and every texel
// stored is a finite, normal half float unlike every other.
#[test]
fn the_ambient_split_survives_the_lit_colour_target() {
    let Some((device, queue)) = test_support::device() else {
        return;
    };
    let source = format!(
        r#"{}
@group(0) @binding(0) var written:texture_storage_2d<rgba16float,write>;
@group(0) @binding(1) var stored:texture_2d<f32>;
@group(0) @binding(2) var decoded:texture_storage_2d<rgba32float,write>;
@compute @workgroup_size(8,8) fn encode(@builtin(global_invocation_id) id:vec3<u32>) {{
 if any(id.xy>=textureDimensions(written)) {{
  return;
 }}
 let share=f32(id.x%24u)/23.;
 let albedo_state=id.x/24u;
 var albedo=-1.;
 if albedo_state>0u {{
  albedo=f32(albedo_state-1u)/18.;
 }}
 let sky=f32(id.y)/63.;
 let split=gbuffer_encode_ambient_split(vec3(1.-share),vec3(share),albedo,sky);
 textureStore(written,id.xy,vec4(0.,0.,0.,split));
}}
@compute @workgroup_size(8,8) fn decode(@builtin(global_invocation_id) id:vec3<u32>) {{
 if any(id.xy>=textureDimensions(stored)) {{
  return;
 }}
 let ambient=gbuffer_ambient(vec4(1.,1.,1.,0.),textureLoad(stored,id.xy,0).a);
 textureStore(decoded,id.xy,vec4(ambient.multi.x,ambient.diffuse.x,ambient.albedo,ambient.sky_visibility));
}}
"#,
        crate::shading::compose(&[&crate::shading::GBUFFER])
    );
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ambient split round trip"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = |entry| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let target = |label, format| {
        crate::view::targets::target_with_usage(
            &device,
            label,
            SPLIT_SIZE,
            format,
            wgpu::TextureUsages::STORAGE_BINDING,
        )
    };
    let lit = target("lit colour", crate::shading::gbuffer::COLOR);
    let decoded = target("decoded split", wgpu::TextureFormat::Rgba32Float);
    let mut encoder = device.create_command_encoder(&Default::default());
    for (entry, views) in [
        ("encode", vec![(0, &lit)]),
        ("decode", vec![(1, &lit), (2, &decoded)]),
    ] {
        let pipeline = pipeline(entry);
        let entries: Vec<_> = views
            .iter()
            .map(|&(binding, view)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(SPLIT_SIZE[0].div_ceil(8), SPLIT_SIZE[1].div_ceil(8), 1);
    }
    queue.submit([encoder.finish()]);
    // What the target stored: each texel's alpha as binary16 bits.
    let mut codes: Vec<u16> = test_support::read(&device, &queue, lit.texture(), 8)
        .chunks_exact(8)
        .map(|texel| u16::from_le_bytes([texel[6], texel[7]]))
        .collect();
    for &code in &codes {
        let exponent = (code >> 10) & 31;
        assert!(
            code & 0x8000 == 0 && (1..31).contains(&exponent),
            "the half float {code:#06x} is not a positive, finite, normal one"
        );
    }
    codes.sort_unstable();
    codes.dedup();
    assert_eq!(
        codes.len(),
        (SPLIT_SIZE[0] * SPLIT_SIZE[1]) as usize,
        "two splits share a half float"
    );
    let values: Vec<[f32; 4]> =
        bytemuck::pod_collect_to_vec(&test_support::read(&device, &queue, decoded.texture(), 16));
    for (texel, [multi, diffuse, albedo, sky_visibility]) in values.into_iter().enumerate() {
        let (x, y) = (texel as u32 % SPLIT_SIZE[0], texel as u32 / SPLIT_SIZE[0]);
        let share_step = x % 24;
        let albedo_state = x / 24;
        let share = share_step as f32 / 23.;
        assert!(
            (multi - share).abs() <= 1e-6 && (diffuse - (1. - share)).abs() <= 1e-6,
            "share {share_step}/23, albedo state {albedo_state}, sky {y}: multiple scattering {multi}, diffuse {diffuse}"
        );
        if albedo_state == 0 {
            assert!(
                albedo < 0.,
                "share {share_step}/23 without an albedo: {albedo}"
            );
        } else {
            let given = (albedo_state - 1) as f32 / 18.;
            assert!(
                (albedo - given).abs() <= 1e-6,
                "share {share_step}/23: albedo {albedo} for {given}"
            );
        }
        let expected_sky = y as f32 / 63.;
        assert!(
            (sky_visibility - expected_sky).abs() <= 1e-6,
            "sky {y}/63: sky_visibility {sky_visibility} for {expected_sky}"
        );
    }
}

// Plausible defects: the normal turned by the visibility rather than the
// occlusion (1 - visibility), the stand-in word's (1, 0, 0, 0) or a texel
// without a bent normal turning the normal toward +Z or to NaN, or a bent
// normal behind the surface turning it. Each expected value is worked by
// hand from occlusion_bent_normal's contract (shading/occlusion.wgsl); the
// bound is f32 rounding.
#[test]
fn the_bent_normal_turns_the_normal_as_far_as_it_is_occluded() {
    let up = [0., 0., 1., 0.];
    let diagonal = std::f32::consts::FRAC_1_SQRT_2;
    // (texel, normal), and the direction it gathers from.
    let cases = [
        ([1., 0., 0., 0.], up, [0., 0., 1.]),
        ([0.5, 0., 0., 0.], up, [0., 0., 1.]),
        ([0.5, 0., 0., -1.], up, [0., 0., 1.]),
        ([0.5, 1., 0., 0.], up, [0., 0., 1.]),
        ([1., 0.6, 0., 0.8], up, [0., 0., 1.]),
        ([0., 0.6, 0., 0.8], up, [0.6, 0., 0.8]),
        // Halfway between the normal and a bent normal 45 degrees off it.
        (
            [0.5, diagonal, 0., diagonal],
            up,
            [0.382_683_4, 0., 0.923_879_5],
        ),
        // (0, 0.8, 0.4) normalized: (0, 2, 1) / sqrt(5).
        (
            [0.5, 0., 0.6, 0.8],
            [0., 1., 0., 0.],
            [0., 0.894_427_2, 0.447_213_6],
        ),
    ];
    let inputs: Vec<[f32; 4]> = cases
        .iter()
        .flat_map(|(texel, normal, _)| [*texel, *normal])
        .collect();
    let Some(rows) = observe(
        &inputs,
        r#" for (var i=0u;i<CASES/2u;i++) {
  result[i]=vec4(occlusion_bent_normal(cases[2u*i],cases[2u*i+1u].xyz),0.);
 }"#,
        cases.len(),
    ) else {
        return;
    };
    for ((texel, normal, expected), row) in cases.iter().zip(&rows) {
        for channel in 0..3 {
            assert!(
                (row[channel] - expected[channel]).abs() <= 1e-6,
                "texel {texel:?} on normal {normal:?} gathers from {row:?}, not {expected:?}"
            );
        }
    }
}

// Plausible defects (#1049): cone-based specular occlusion ignoring XeGTAO's
// bent-normal direction (darkening reflections aimed into the open visibility
// cone as much as those aimed into the occluder), dividing 0/0 to NaN at zero
// roughness, raising full visibility above 1 through the multi-bounce fit,
// failing to fall back to Lagarde's scalar occlusion when no bent normal is
// recorded, or letting smooth-metal cone clamp (alpha <= 0.01) leak sky
// reflections when non-directional material or volume sky visibility is 0.
#[test]
fn cone_specular_occlusion_follows_the_bent_normal_cone() {
    let Some(rows) = observe(
        &[[0.; 4]],
        r#" let bent=normalize(vec3(.70710677,0.,.70710677));
 let ao_texel=vec4(.5,bent);
 let toward_open=SpecularLobe(vec3(1.),bent,.35,.7);
 let toward_occluder=SpecularLobe(vec3(1.),normalize(vec3(-.70710677,0.,.70710677)),.35,.7);
 let mirror_lobe=SpecularLobe(vec3(1.),vec3(-.70710677,0.,.70710677),0.,.7);
 let f0_dielectric=vec3(.04);
 let f0_metal=vec3(1.);
 // 0: dielectric base lobe aimed into open cone vs into occluder.
 result[0]=vec4(
  occlusion_environment_bent(toward_open,false,vec3(0.),vec3(1.),1.,ao_texel,1.,f0_dielectric).x,
  occlusion_environment_bent(toward_occluder,false,vec3(0.),vec3(1.),1.,ao_texel,1.,f0_dielectric).x,
  occlusion_environment_bent(toward_open,true,vec3(0.),vec3(1.),1.,ao_texel,1.,f0_metal).x,
  occlusion_environment_bent(toward_occluder,true,vec3(0.),vec3(1.),1.,ao_texel,1.,f0_metal).x,
 );
 // 1: metal multi-bounce aimed into open cone vs into occluder, and mirror NaN/clamp checks.
 result[1]=vec4(
  occlusion_environment_bent(toward_open,false,vec3(0.),vec3(1.),1.,ao_texel,1.,f0_metal).x,
  occlusion_environment_bent(toward_occluder,false,vec3(0.),vec3(1.),1.,ao_texel,1.,f0_metal).x,
  specular_ao_cones(bent,.5,0.,mirror_lobe.direction),
  occlusion_environment_bent(mirror_lobe,false,vec3(0.),vec3(1.),1.,ao_texel,0.,f0_metal).x,
 );
 // 2: fallback to Lagarde when bent normal is absent or visibility is open, and material AO = 0.
 let no_bent=vec4(.5,0.,0.,0.);
 result[2]=vec4(
  occlusion_environment_bent(toward_open,false,vec3(0.),vec3(1.),1.,no_bent,1.,f0_dielectric).x,
  specular_occlusion(toward_open.nv,toward_open.roughness,false,.5,f0_dielectric).x,
  occlusion_environment_bent(mirror_lobe,false,vec3(0.),vec3(1.),0.,ao_texel,1.,f0_metal).x,
  occlusion_environment_bent(toward_open,false,vec3(0.),vec3(1.),1.,vec4(1.,0.,0.,0.),1.,f0_metal).x,
 );
 // 3: Filament smooth-metal fade smoothstep(0.01, 0.09, alpha) against an occluded lobe (ao == 0).
 result[3]=vec4(
  specular_ao_cones(bent,.5,.05,toward_occluder.direction),
  specular_ao_cones(bent,.5,.2,toward_occluder.direction),
  0.,
  0.,
 );"#,
        4,
    ) else {
        return;
    };
    let [open_dielectric, occ_dielectric, open_coat, occ_coat] = rows[0];
    assert!(
        (open_dielectric - 1.).abs() <= 1e-5 && (open_coat - 1.).abs() <= 1e-5,
        "a narrow lobe aimed down the open 45-degree bent-normal cone must stay unoccluded: {:?}",
        rows[0]
    );
    assert!(
        occ_dielectric < 0.05 && occ_coat < 0.05,
        "a lobe aimed 90 degrees away into the occluded half-space must be occluded: {:?}",
        rows[0]
    );
    let [open_metal, occ_metal, mirror_cone, mirror_closed_sky] = rows[1];
    assert!(
        (open_metal - 1.).abs() <= 1e-5 && occ_metal < 0.1,
        "white metal cone occlusion must preserve open directions without exceeding 1 and darken occluded ones: {:?}",
        rows[1]
    );
    assert!(
        mirror_cone == 1. && mirror_closed_sky == 0.,
        "zero-roughness cone AO must be finite 1 while closed sky_visibility=0 still darkens smooth metal to 0: {:?}",
        rows[1]
    );
    let [fallback_bent, lagarde, material_zero, full_open] = rows[2];
    assert!(
        (fallback_bent - lagarde).abs() <= 1e-6 && material_zero == 0. && full_open == 1.,
        "missing bent normal must match Lagarde and zero material AO must darken smooth metal: {:?}",
        rows[2]
    );
    let [mirror_fade_005, mid_fade_02, _, _] = rows[3];
    assert!(
        mirror_fade_005 == 1. && (mid_fade_02 - 175.0 / 256.0).abs() <= 1e-6,
        "smooth-metal fade must return 1 at roughness 0.05 and 175/256 at roughness 0.2: {:?}",
        rows[3]
    );
}

// Plausible defects (D-189): dividing a grazing specular cap by its full-sphere
// solid angle `1 - cos_as` while the upper-hemisphere visibility cap stops at
// 90 degrees leaves a ~34% step jump between `visibility = 65534 / 65535` and
// `1.0` and crushes unbent grazing roads (`v = 0.98`, `nv = 0.04`) below 0.2,
// causing binary per-pixel speckle on distant roads; or an over-correction
// suppresses directional grazing occlusion when a wall actually blocks the
// reflection direction.
#[test]
fn grazing_cone_specular_occlusion_has_no_full_visibility_step_and_matches_unbent_lagarde() {
    let Some(rows) = observe(
        &[[0.; 4]],
        r#" let n=vec3(0.,0.,1.);
 let nv=.04;
 let rough=.3;
 let view=normalize(vec3(-sqrt(1.-nv*nv),0.,nv));
 let dir=normalize(mix(reflect(-view,n),n,pow(rough,4.)));
 let f0=vec3(.04);
 let sub_one=65534./65535.;
 let jittered_bent=normalize(vec3(.015,0.,1.));
 // 0: unbent grazing continuity at 65534/65535 -> 1.0 and equivalence to Lagarde at v = 0.98.
 result[0]=vec4(
  occlusion_environment_bent(SpecularLobe(vec3(1.),dir,rough,nv),true,vec3(0.),vec3(1.),1.,vec4(sub_one,n),1.,f0).x,
  occlusion_environment_bent(SpecularLobe(vec3(1.),dir,rough,nv),true,vec3(0.),vec3(1.),1.,vec4(sub_one,jittered_bent),1.,f0).x,
  occlusion_environment_bent(SpecularLobe(vec3(1.),dir,rough,nv),true,vec3(0.),vec3(1.),1.,vec4(.98,n),1.,f0).x,
  specular_ao_lagarde(nv,.98,rough),
 );
 // 1: directional grazing wall (v = 0.5): bent away from reflection vs bent toward reflection.
 let bent_into_open=normalize(vec3(.70710677,0.,.70710677));
 let bent_away=normalize(vec3(-.70710677,0.,.70710677));
 result[1]=vec4(
  occlusion_environment_bent(SpecularLobe(vec3(1.),dir,rough,nv),false,vec3(0.),vec3(1.),1.,vec4(.5,bent_into_open),1.,f0).x,
  occlusion_environment_bent(SpecularLobe(vec3(1.),dir,rough,nv),false,vec3(0.),vec3(1.),1.,vec4(.5,bent_away),1.,f0).x,
  0.,
  0.,
 );"#,
        2,
    ) else {
        return;
    };
    let [unbent_sub_one, jittered_sub_one, unbent_98, lagarde_98] = rows[0];
    assert!(
        (1. - unbent_sub_one).abs() <= 1e-4 && jittered_sub_one > 0.99,
        "grazing cone occlusion jumped at full visibility: {:?}",
        rows[0]
    );
    assert!(
        (unbent_98 - lagarde_98).abs() <= 1e-4 && unbent_98 > 0.97,
        "unbent grazing cone occlusion diverged from Lagarde: {:?}",
        rows[0]
    );
    let [grazing_open, grazing_occluded, _, _] = rows[1];
    assert!(
        (grazing_open - 1.).abs() <= 1e-5 && grazing_occluded < 0.05,
        "grazing cone occlusion lost directional wall separation: {:?}",
        rows[1]
    );
}
