//! Real GPU rasterization compared with an independently supersampled reference.
//! This catches reversed neighborhood directions and broken search/area sampling
//! that shader validation alone cannot detect. No application startup gate.
use super::*;
use crate::test_support::{half, hdr_texture, read};

/// The fixture's format, the RGBA16F SMAA reads and writes in post.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

fn image_target(device: &wgpu::Device, size: [u32; 2]) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("SMAA diagonal fixture"),
        size: wgpu::Extent3d {
            width: size[0],
            height: size[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// SMAA's presets, as `Settings::smaa_quality` names them.
const QUALITIES: [SmaaQuality; 4] = [
    SmaaQuality::Low,
    SmaaQuality::Medium,
    SmaaQuality::High,
    SmaaQuality::Ultra,
];

// Defect: replacing the colour detector's centre-to-second-neighbour contrast
// with the luma detector's adjacent-pixel contrast reverses these decisions.
// The oracle is hand arithmetic from SMAAColorEdgeDetectionPS (iryoku/smaa
// 27fad0b, SMAA.hlsl lines 791-805), not a CPU copy of the shader:
//
// second neighbour / neighbour / centre, in sRGB:
// 0.125 / 0.5  / 0.75: edge 0.25, largest contrast 0.625 > 2*0.25 => suppress.
// 0.125 / 0.75 / 0.5:  edge 0.25, largest contrast 0.375 < 2*0.25 => retain.
// Adjacent-pixel second contrasts would be 0.375 and 0.625 respectively,
// giving the opposite answers. Both edges exceed every preset's threshold;
// the inequalities have enough margin for RGBA16F quantization.
// Shader compilation cannot establish these sampled-pixel decisions.
#[test]
fn color_local_contrast_matches_reference_pixel_pairs() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [8, 8];
    let mut smaa = Smaa::new(&device, size[0], size[1], FORMAT);
    smaa.hold_tables(&Tables::new(&device, &queue));
    let output = image_target(&device, size).create_view(&Default::default());
    for quality in QUALITIES {
        for axis in 0..2 {
            // A contrast in any RGB channel is an edge in colour detection;
            // luma detection would lose especially the blue-only contrast.
            for channel in 0..3 {
                for (neighbour, centre, retained) in [(0.5, 0.75, false), (0.75, 0.5, true)] {
                    let mut texels = Vec::new();
                    for y in 0..size[1] {
                        for x in 0..size[0] {
                            let level = match [x, y][axis] {
                                2 => 0.125,
                                3 => neighbour,
                                _ => centre,
                            };
                            let mut pixel = [0., 0., 0., 1.];
                            pixel[channel] = crate::shading::srgb::to_linear(level);
                            texels.push(pixel);
                        }
                    }
                    let input = hdr_texture(&device, &queue, size, &texels);
                    let mut encoder = device.create_command_encoder(&Default::default());
                    smaa.encode(
                        (&device, &crate::view::compile::Compiler::new(&device)),
                        &mut encoder,
                        &input,
                        &output,
                        quality,
                        None,
                    );
                    queue.submit([encoder.finish()]);
                    let edges = read(
                        &device,
                        &queue,
                        smaa.targets.as_ref().unwrap().edges.texture(),
                        2,
                    );
                    // Probe (4,4): immediate neighbours in the other axis,
                    // and right/bottom, have the centre's colour.
                    let offset = ((4 * size[0] + 4) * 2) as usize;
                    let observed = [edges[offset], edges[offset + 1]];
                    let mut expected = [0, 0];
                    expected[axis] = if retained { 255 } else { 0 };
                    assert_eq!(
                        observed, expected,
                        "{quality:?}, axis {axis}, RGB channel {channel}, neighbour {neighbour}, centre {centre}: colour-reference local contrast"
                    );
                }
            }
        }
    }
}

/// The triangle's level on black for an edge of contrast 32/255, about
/// 0.125, in the sRGB encoding SMAA detects edges on: between Medium's
/// threshold (0.1) and Low's (0.15).
fn faint() -> f32 {
    crate::shading::srgb::to_linear(32. / 255.)
}

/// Absolute coverage error of a triangle's slanted edge on black, raw and
/// through SMAA, against an independent reference, away from the viewport
/// boundary.
struct Coverage {
    raw_error: f64,
    smaa_error: f64,
}

/// A triangle on black filling the frame's left side up to a slanted edge,
/// which `coverage` measures.
#[derive(Clone, Copy)]
struct Edge {
    /// The triangle's level, 1 white.
    level: f32,
    /// The edge is exactly 45° in pixels, a quarter pixel right of the
    /// frame's corner, rather than about 46°.
    exact: bool,
    /// Mirrored top to bottom, so the edge falls to the right rather than
    /// rising.
    falling: bool,
}

impl Edge {
    const WHITE: Self = Self {
        level: 1.,
        exact: false,
        falling: false,
    };
}

/// `edge` at `size` through `smaa`. Hardware rasterization supplies input
/// and reference; the reference is rendered at 16x each dimension, then
/// averaged without using SMAA logic.
fn coverage(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    smaa: &mut Smaa,
    size: [u32; 2],
    edge: Edge,
    quality: SmaaQuality,
) -> Coverage {
    let Edge {
        level,
        exact,
        falling,
    } = edge;
    let mirror: f32 = if falling { -1. } else { 1. };
    // The apex's clip x, and a horizontal shift.
    let (apex, shift): (f32, f32) = if exact {
        let pixel = 2. / size[0] as f32;
        (-1. + pixel * size[1] as f32, pixel / 4.)
    } else {
        (0.43, 0.)
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("independent diagonal geometry"),
        source: wgpu::ShaderSource::Wgsl(
            format!(
                r#"
                @vertex fn fullscreen(@builtin(vertex_index) i:u32)->@builtin(position) vec4<f32> {{
                    let p=array<vec2<f32>,3>(vec2<f32>(-1.0,-1.0),vec2<f32>(-1.0,1.0),vec2<f32>({apex:?},1.0));
                    return vec4<f32>((p[i]+vec2<f32>({shift:?},0.0))*vec2<f32>(1.0,{mirror:?}),0.0,1.0);
                }}
                @fragment fn white()->@location(0) vec4<f32> {{ return vec4<f32>({level:?}); }}
            "#
            )
            .into(),
        ),
    });
    let raster = pipeline(
        &crate::view::compile::Creator::now(device),
        &shader,
        "white",
        "fullscreen",
        FORMAT,
        &[],
        None,
    )
    .now();
    let render = |target: &wgpu::Texture| {
        let view = target.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("reference triangle"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&raster);
            pass.draw(0..3, 0..1);
        }
        queue.submit([encoder.finish()]);
    };
    smaa.resize(size[0], size[1]);
    let input = image_target(device, size);
    let output = image_target(device, size);
    let supersampled = image_target(device, [size[0] * 16, size[1] * 16]);
    render(&input);
    render(&supersampled);
    let mut encoder = device.create_command_encoder(&Default::default());
    smaa.encode(
        (device, &crate::view::compile::Compiler::new(device)),
        &mut encoder,
        &input.create_view(&Default::default()),
        &output.create_view(&Default::default()),
        quality,
        None,
    );
    queue.submit([encoder.finish()]);
    // Each texel's red channel, in 8-bit code values.
    let red = |texture: &wgpu::Texture| -> Vec<f64> {
        read(device, queue, texture, 8)
            .chunks_exact(8)
            .map(|texel| f64::from(half(texel)) * 255.)
            .collect()
    };
    let raw = red(&input);
    let aa = red(&output);
    let high = red(&supersampled);
    let (mut raw_error, mut smaa_error) = (0.0f64, 0.0f64);
    for y in 0..size[1] as usize {
        for x in 0..size[0] as usize {
            let mut total = 0.;
            for sy in 0..16 {
                for sx in 0..16 {
                    total += high[(y * 16 + sy) * size[0] as usize * 16 + x * 16 + sx];
                }
            }
            let value = total / 256.0;
            let i = y * size[0] as usize + x;
            // Exclude the viewport boundary, which has no outside image.
            if x > 1 && y > 1 && x + 2 < size[0] as usize && y + 2 < size[1] as usize {
                raw_error += (raw[i] - value).abs();
                smaa_error += (aa[i] - value).abs();
            }
        }
    }
    Coverage {
        raw_error,
        smaa_error,
    }
}

// Defects: a preset's pipeline constants that do not reach the shader, so
// every preset runs as SMAA was built; a broken preset path (diagonal or
// corner detection, a search length) that leaves edges aliased, blends the
// wrong way or blends where no edge is; and a threshold that is not the
// preset's. The oracle is each triangle's independently supersampled
// coverage. Each preset, switched to on the same SMAA as a game switches it,
// must bring the white triangle's slanted edge closer to it, and High and
// Ultra, whose diagonal detection exists for such edges, closer than Medium.
// An edge of contrast between Medium's and Low's thresholds is one Low must
// leave exactly as rasterized and Medium must smooth. SMAA.hlsl searches a
// rising diagonal (SMAASearchDiag1) and a falling one (SMAASearchDiag2) to
// the same length and reads both from the same diagonal areas, so High and
// Ultra must bring an exact 45° edge and its mirror image within a quarter
// of each other's error: a lost line end on one side (Bevy's `d.z`) breaks
// that.
#[test]
fn every_preset_approaches_supersampled_rasterization() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let mut smaa = Smaa::new(&device, 1, 1, FORMAT);
    smaa.hold_tables(&Tables::new(&device, &queue));
    let faint_edge = Edge {
        level: faint(),
        ..Edge::WHITE
    };
    for size in [[128, 96], [192, 128]] {
        let mut white = Vec::new();
        let mut faint = Vec::new();
        for quality in QUALITIES {
            for (edge, errors) in [(Edge::WHITE, &mut white), (faint_edge, &mut faint)] {
                let c = coverage(&device, &queue, &mut smaa, size, edge, quality);
                eprintln!(
                    "{quality:?} {size:?} level {}: raw absolute coverage error={:.2}; SMAA={:.2}",
                    edge.level, c.raw_error, c.smaa_error
                );
                errors.push((quality, c.raw_error, c.smaa_error));
            }
            if matches!(quality, SmaaQuality::High | SmaaQuality::Ultra) {
                let [rising, falling] = [false, true].map(|falling| {
                    let edge = Edge {
                        exact: true,
                        falling,
                        ..Edge::WHITE
                    };
                    coverage(&device, &queue, &mut smaa, size, edge, quality).smaa_error
                });
                eprintln!("{quality:?} {size:?} 45°: rising {rising:.2}; falling {falling:.2}");
                assert!(
                    rising.max(falling) < 1.25 * rising.min(falling),
                    "{quality:?} {size:?}: a 45° edge rising ({rising}) and falling ({falling}) must come out alike"
                );
            }
        }
        let error = |errors: &[(SmaaQuality, f64, f64)], quality| {
            let &(_, raw, smaa) = errors.iter().find(|(q, ..)| *q == quality).unwrap();
            (raw, smaa)
        };
        for &(quality, raw, smaa) in &white {
            assert!(
                smaa < raw * 0.9,
                "{quality:?} {size:?}: SMAA must improve diagonal coverage against independently rasterized reference"
            );
        }
        let (_, medium) = error(&white, SmaaQuality::Medium);
        for quality in [SmaaQuality::High, SmaaQuality::Ultra] {
            let (_, diagonal) = error(&white, quality);
            assert!(
                diagonal < medium,
                "{quality:?} {size:?}: {diagonal} must be closer to the reference than Medium's {medium}"
            );
        }
        let (raw, low) = error(&faint, SmaaQuality::Low);
        assert_eq!(
            low, raw,
            "{size:?}: Low must leave a 0.125 edge as rasterized"
        );
        let (raw, medium) = error(&faint, SmaaQuality::Medium);
        assert!(
            medium < raw * 0.9,
            "{size:?}: Medium must smooth a 0.125 edge: {medium} against raw {raw}"
        );
    }
}

/// SearchTex.py's `bilinear` (iryoku/smaa 27fad0b, `Scripts/SearchTex.py`):
/// what a search's fetch, a quarter pixel left of and an eighth above the
/// current pixel, reads from the edges of the four texels around it, `e[3]`
/// the current pixel's, `e[2]` its left neighbour's and `e[0]`, `e[1]` the
/// row above's.
fn fetch(e: [bool; 4]) -> f32 {
    let e = e.map(|edge| f32::from(u8::from(edge)));
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    lerp(lerp(e[0], e[1], 0.75), lerp(e[2], e[3], 0.75), 0.875)
}

/// The four texels' edges of combination `index`, `e[0]` its high bit.
fn combination(index: u32) -> [bool; 4] {
    [8, 4, 2, 1].map(|bit| index & bit != 0)
}

/// SearchTex.py's `deltaLeft` and `deltaRight`: how many pixels a search to
/// the left, and one to the right, advance in their last step, given the
/// crossing edges `left` and the line's own edges `top` of its fetch.
fn deltas(left: [bool; 4], top: [bool; 4]) -> [u8; 2] {
    let mut to_left = 0;
    if top[3] {
        to_left += 1;
    }
    if to_left == 1 && top[2] && !left[1] && !left[3] {
        to_left += 1;
    }
    let mut to_right = 0;
    if top[3] && !left[1] && !left[3] {
        to_right += 1;
    }
    if to_right == 1 && top[2] && !left[0] && !left[2] {
        to_right += 1;
    }
    [to_left, to_right]
}

/// `smaa.wgsl` with a pass that writes `search_length` of every fetch: the
/// texel's x chooses the crossing edges' combination and its y the line's,
/// sixteen each, and each third of the target one perturbation of the
/// fetched value, by a quarter of a table texel down, none and up.
static SEARCH_PROBE: crate::shading::Module = crate::shading::Module {
    name: "SMAA search length probe",
    source: r"
    @vertex fn probe_vertex(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
        return vec4<f32>(vec2<f32>(vec2<u32>(index & 1u, index >> 1u)) * 4.0 - 1.0, 0.0, 1.0);
    }
    fn probe_fetch(index: u32) -> f32 {
        let e = vec4<f32>((vec4<u32>(index) & vec4<u32>(8u, 4u, 2u, 1u)) != vec4<u32>(0u));
        return mix(mix(e.x, e.y, 0.75), mix(e.z, e.w, 0.75), 0.875);
    }
    @fragment fn probe(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
        let texel = vec2<u32>(position.xy);
        let shift = (vec2<f32>(texel / 16u) - 1.0) / 128.0;
        let e = saturate(vec2<f32>(probe_fetch(texel.x % 16u), probe_fetch(texel.y % 16u)) + shift);
        return vec4<f32>(search_length(e, 0.0), search_length(e, 0.5), 0.0, 255.0) / 255.0;
    }
    ",
    deps: &[&SMAA],
};

// Defect: a search-table address that returns another fetch's length. Three's
// `bias + e.x * 0.5` puts a left search's crossing edges at all four texels
// (`e.x` 1) on the boundary between the table's halves, where the point
// sampler returns the right searches' first texel: 2 pixels for a line the
// crossing edge stops after 1, so `search_length(vec2(1.0, 0.90625), 0.0)`
// was 2. The oracle is the table's own generator, SearchTex.py, restated in
// `deltas` above from its source: the shader's `search_length`, sampling the
// uploaded table on the GPU, must return the generator's length for all 256
// fetches a search can make, each way, and for the same fetches off by a
// quarter of a table texel (1/128), twice what an 8-bit bilinear filter can
// be off by, so an address that only just reaches its texel fails too.
#[test]
fn search_length_is_the_generators_for_every_fetch() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let tables = Tables::new(&device, &queue);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("SMAA search length probe"),
        source: wgpu::ShaderSource::Wgsl(crate::shading::compose(&[&SEARCH_PROBE]).into()),
    });
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let probe = pipeline(
        &crate::view::compile::Creator::now(&device),
        &shader,
        "probe",
        "probe_vertex",
        format,
        &preset(SmaaQuality::Medium),
        None,
    )
    .now();
    let point = device.create_sampler(&wgpu::SamplerDescriptor::default());
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("SMAA search length probe"),
        layout: &probe.get_bind_group_layout(0),
        entries: &[texture(4, &tables.search), sampler(5, &point)],
    });
    let lengths = target(&device, [48, 48], format, "SMAA search lengths");
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SMAA search length probe"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &lengths,
                resolve_target: None,
                depth_slice: None,
                ops: Default::default(),
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&probe);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
    queue.submit([encoder.finish()]);
    let observed = read(&device, &queue, lengths.texture(), 4);
    for y in 0..48 {
        for x in 0..48 {
            let (left, top) = (combination(x % 16), combination(y % 16));
            let texel = ((y * 48 + x) * 4) as usize;
            assert_eq!(
                observed[texel..texel + 2],
                deltas(left, top),
                "crossing edges {left:?} (fetched {}), line edges {top:?} (fetched {}), \
                 perturbation {:?}/128: [left, right] search lengths",
                fetch(left),
                fetch(top),
                [x / 16, y / 16].map(|third| third as i32 - 1),
            );
        }
    }
}

/// A 16x8 image, dark left of a boundary and white right of it, the
/// boundary at column 8 in the top four rows and column 9 below; from
/// column 13 the white is `faint_step` darker in the sRGB encoding.
fn stepped_boundary(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    faint_step: f32,
) -> wgpu::TextureView {
    let mut texels = Vec::new();
    for y in 0..8 {
        for x in 0..16 {
            let level = match x {
                _ if x < if y < 4 { 8 } else { 9 } => 0.,
                _ if x < 13 => 1.,
                _ => 1. - faint_step,
            };
            let level = crate::shading::srgb::to_linear(level);
            texels.push([level, level, level, 1.]);
        }
    }
    hdr_texture(device, queue, [16, 8], &texels)
}

/// SMAA at 16x8 after one Medium frame of `stepped_boundary`.
fn after_stepped_boundary(device: &wgpu::Device, queue: &wgpu::Queue) -> Smaa {
    let size = [16, 8];
    let mut smaa = Smaa::new(device, size[0], size[1], FORMAT);
    smaa.hold_tables(&Tables::new(device, queue));
    let input = stepped_boundary(device, queue, 0.06);
    let output = image_target(device, size).create_view(&Default::default());
    let mut encoder = device.create_command_encoder(&Default::default());
    smaa.encode(
        (device, &crate::view::compile::Compiler::new(device)),
        &mut encoder,
        &input,
        &output,
        SmaaQuality::Medium,
        None,
    );
    queue.submit([encoder.finish()]);
    smaa
}

// Defects: edge detection that marks every pixel (no discard), none (no
// reference or no replace), or a pixel whose contrast is under the preset's
// threshold. The frame's weight pass does not keep the mask, so the frame's
// edge detection pipeline and inputs are drawn again, by the frame's own
// `draw`, into a mask the test reads. The oracle is the fixture: the only
// contrasts of 1 are across the boundary, so the marked pixels are those
// just right of it in each row and the one under its step, (8, 4), whose
// upper neighbour is white; the 0.06 step at column 13 is under Medium's 0.1
// (SMAA.hlsl, SMAA_PRESET_MEDIUM) and marks nothing. The edge target holds
// the same pixels' edges, a left edge in red and a top edge in green.
#[test]
fn edge_detection_marks_only_the_pixels_with_an_edge() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let smaa = after_stepped_boundary(&device, &queue);
    let edges = target(&device, [16, 8], EDGES, "a test's edges");
    let mask = target(&device, [16, 8], MASK, "a test's mask");
    let mut encoder = device.create_command_encoder(&Default::default());
    draw(
        &mut encoder,
        &smaa.preset.ready().unwrap().detect,
        &smaa.bindings.as_ref().unwrap().groups[0],
        &edges,
        Some((&mask, MARKS)),
        None,
    );
    queue.submit([encoder.finish()]);
    let mask = read(&device, &queue, mask.texture(), 1);
    let edges = read(&device, &queue, edges.texture(), 2);
    for y in 0..8 {
        for x in 0..16 {
            let left = x == if y < 4 { 8 } else { 9 };
            let top = (x, y) == (8, 4);
            let texel = y * 16 + x;
            assert_eq!(
                (mask[texel], [edges[texel * 2], edges[texel * 2 + 1]]),
                (
                    u8::from(left || top),
                    [left, top].map(|edge| if edge { 255 } else { 0 })
                ),
                "({x}, {y}): the mask, and the [left, top] edges"
            );
        }
    }
}

/// The weights the frame's own weight pipeline and inputs give, drawn by
/// the frame's `draw`, with every texel of a mask of the test's set to
/// `mask`.
fn weights_under(device: &wgpu::Device, queue: &wgpu::Queue, smaa: &Smaa, mask: u32) -> Vec<u8> {
    let size = [16, 8];
    let weights = target(device, size, WEIGHTS, "weights under a test's mask");
    let stencil = target(device, size, MASK, "a test's mask");
    let mut encoder = device.create_command_encoder(&Default::default());
    draw(
        &mut encoder,
        &smaa.preset.ready().unwrap().calculate,
        &smaa.bindings.as_ref().unwrap().groups[1],
        &weights,
        Some((
            &stencil,
            wgpu::Operations {
                load: wgpu::LoadOp::Clear(mask),
                store: wgpu::StoreOp::Discard,
            },
        )),
        None,
    );
    queue.submit([encoder.finish()]);
    read(device, queue, weights.texture(), 4)
}

// Defects: a weight pass that ignores the mask (compare always), and a mask
// that leaves out a pixel whose weights are not zero. The frame's weight
// pipeline, drawn over the frame's edges under a mask the test sets, must
// write nothing where the mask is unmarked, whatever the edges; and under a
// mask marked everywhere must give exactly the weights the frame's own pass
// gave under edge detection's mask, some of them not zero at the boundary's
// step: the mask saves the pass's work and changes no weight.
#[test]
fn the_weight_pass_runs_only_where_the_mask_is_marked() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let smaa = after_stepped_boundary(&device, &queue);
    let frame = read(
        &device,
        &queue,
        smaa.targets.as_ref().unwrap().weights.texture(),
        4,
    );
    assert!(
        frame.iter().any(|&weight| weight != 0),
        "the boundary's step must be given blending weights"
    );
    assert!(
        weights_under(&device, &queue, &smaa, 0)
            .iter()
            .all(|&weight| weight == 0),
        "no weight may be written where the mask is unmarked"
    );
    assert_eq!(
        weights_under(&device, &queue, &smaa, MARKED),
        frame,
        "the weights with every pixel marked must be the frame's"
    );
}

// Defect: neighbourhood blending that takes from one side of a pixel crossed
// by lines on two opposite sides (SMAA 2.7's, as Three ports it), where
// SMAANeighborhoodBlendingPS (SMAA.hlsl, iryoku/smaa 27fad0b) takes from
// both in proportion to their weights. The fixture is a white dash four
// pixels long and one high, at row 4 of nine; above it the image has no red
// and below it no green, and the rest of the dash's row has neither. Blue is
// 1 everywhere. Every contrast is 1 in red or in green, which colour edge
// detection treats alike, so the image is its own mirror image top to bottom
// with red and green exchanged, and SMAA's result must be too: a pixel's red
// in one row is its green in the mirrored row. A dash pixel loses red only
// to the row above and green only to the row below, and one-sided blending
// takes all of one and none of the other. The allowance is 2/256 of the
// contrast: each of the two fetches mixes through a bilinear filter of 8
// fractional bits (Direct3D 11's requirement), in opposite directions. Blue
// must stay 1, within RGBA16F's step at 1 (1/1024) for each fetch: the two
// shares sum to 1, so blending adds and removes nothing. The dash's loss, red
// plus green, must be well over the allowance, so the comparison is of
// blending that happened.
#[test]
fn a_line_one_pixel_wide_blends_with_both_sides_alike() {
    let Some((device, queue)) = crate::test_support::device() else {
        return;
    };
    let size = [16u32, 9];
    let (row, dash) = (4, 6..10);
    let mut texels = Vec::new();
    for y in 0..size[1] {
        for x in 0..size[0] {
            texels.push(match y.cmp(&row) {
                std::cmp::Ordering::Less => [0., 1., 1., 1.],
                std::cmp::Ordering::Greater => [1., 0., 1., 1.],
                std::cmp::Ordering::Equal if dash.contains(&x) => [1., 1., 1., 1.],
                std::cmp::Ordering::Equal => [0., 0., 1., 1.],
            });
        }
    }
    let input = hdr_texture(&device, &queue, size, &texels);
    let output = image_target(&device, size);
    let mut smaa = Smaa::new(&device, size[0], size[1], FORMAT);
    smaa.hold_tables(&Tables::new(&device, &queue));
    let mut encoder = device.create_command_encoder(&Default::default());
    smaa.encode(
        (&device, &crate::view::compile::Compiler::new(&device)),
        &mut encoder,
        &input,
        &output.create_view(&Default::default()),
        SmaaQuality::Medium,
        None,
    );
    queue.submit([encoder.finish()]);
    let bytes = read(&device, &queue, &output, 8);
    let pixel = |x: u32, y: u32| -> [f32; 3] {
        let texel = ((y * size[0] + x) * 8) as usize;
        [0, 2, 4].map(|channel| half(&bytes[texel + channel..]))
    };
    for y in 0..size[1] {
        for x in 0..size[0] {
            let ([red, green, blue], [mirrored_red, mirrored_green, _]) =
                (pixel(x, y), pixel(x, 2 * row - y));
            assert!(
                (red - mirrored_green).abs() <= 2. / 256.
                    && (green - mirrored_red).abs() <= 2. / 256.,
                "({x}, {y}): red {red} and green {green} must be the mirrored row's green \
                 {mirrored_green} and red {mirrored_red}"
            );
            assert!(
                (blue - 1.).abs() <= 2. / 1024.,
                "({x}, {y}): blue {blue} must stay 1"
            );
        }
    }
    for x in dash {
        let [red, green, _] = pixel(x, row);
        assert!(
            (1. - red) + (1. - green) > 16. / 256.,
            "({x}, {row}): the dash must blend with its neighbours: red {red}, green {green}"
        );
    }
}
