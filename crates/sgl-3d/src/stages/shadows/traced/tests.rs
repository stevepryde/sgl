//! Ray-traced shadows observed in real frames on a device with ray queries:
//! the shadow mask against a brute-force CPU oracle of occlusion, the
//! lighting pass taking it where the maps have no shadow, and its history
//! restarting. Each test reports itself unsupported, never passed, where
//! the adapter has no ray queries.
use crate::asset::{Asset, CpuMesh, Vertex};
use crate::content::identity::Identity;
use crate::renderer::test_frame::TestRenderer;
use crate::settings::{self, Settings};
use crate::shading::shadow_mask::{RT_SHADOW_LIGHTS, SHADOW_MASK_DIRECTIONAL, ShadowMaskSlots};
use crate::{
    Backdrop, Camera, DirectionalLight, DirectionalShadow, FrameInput, InstanceState, Light,
    LightId, LightShape, Mobility, Scene, test_support,
};
use glam::{DVec3, DVec4, Mat4, Quat, Vec3};

/// Ray-traced shadows on the hardware path, with nothing else that changes
/// the image from frame to frame.
fn settings(ray_traced_shadows: bool) -> Settings {
    Settings {
        antialiasing: settings::Antialiasing::Off,
        bloom: settings::Bloom::Off,
        atmosphere: false,
        hardware_ray_tracing: true,
        ray_traced_shadows,
        ..Settings::default()
    }
}

/// A floor quad facing +Y at height 0, `half` metres to each side, of
/// material `double_sided` where asked.
fn quad(half: f32, double_sided: bool) -> Asset {
    let mut asset = test_support::cube();
    asset.meshes = vec![CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, z)| Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                position: [x * half, 0., z * half],
                normal: [0., 1., 0.],
                uv: [0.; 2],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 2, 1, 0, 3, 2],
        material: 0,
        deformation: Default::default(),
    }];
    asset.materials[0].double_sided = double_sided;
    asset
}

/// An axis-aligned box: an occluder the oracle tests and a cube instance
/// drawn there.
#[derive(Clone, Copy)]
struct Block {
    centre: Vec3,
    half: Vec3,
    mobility: Mobility,
}

impl Block {
    const fn new(centre: Vec3, half: Vec3, mobility: Mobility) -> Self {
        Self {
            centre,
            half,
            mobility,
        }
    }

    /// Whether the segment from `origin` along unit `direction` over
    /// `[t_min, t_max]` passes through the box grown by `grow` (shrunk where
    /// negative): the slab test.
    fn crosses(
        self,
        grow: f64,
        origin: DVec3,
        direction: DVec3,
        (t_min, t_max): (f64, f64),
    ) -> bool {
        let centre = self.centre.as_dvec3();
        let half = self.half.as_dvec3() + grow;
        let (mut near, mut far) = (t_min, t_max);
        for axis in 0..3 {
            let (from, along) = (origin[axis] - centre[axis], direction[axis]);
            if along.abs() < 1e-12 {
                if from.abs() > half[axis] {
                    return false;
                }
                continue;
            }
            let (a, b) = ((-half[axis] - from) / along, (half[axis] - from) / along);
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
        near < far
    }
}

/// How far the oracle grows and shrinks a box, in metres, for f32 arithmetic
/// to decide a segment as f64 does.
const MARGIN: f64 = 2e-3;

/// Whether `blocks` occlude the segment from `origin` along unit
/// `direction` over `interval`; none where growing or shrinking them by
/// `MARGIN` decides otherwise.
fn occluded(
    blocks: &[Block],
    origin: DVec3,
    direction: DVec3,
    interval: (f64, f64),
) -> Option<bool> {
    let grown = blocks
        .iter()
        .any(|block| block.crosses(MARGIN, origin, direction, interval));
    let shrunk = blocks
        .iter()
        .any(|block| block.crosses(-MARGIN, origin, direction, interval));
    (grown == shrunk).then_some(grown)
}

/// A scene of a floor of `half` metres, `blocks` and `lights`.
fn scene(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    half: f32,
    blocks: &[Block],
    lights: &[Light],
) -> (Scene, Vec<LightId>) {
    with_floor((device, queue), quad(half, false), blocks, lights)
}

fn with_floor(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    ground: Asset,
    blocks: &[Block],
    lights: &[Light],
) -> (Scene, Vec<LightId>) {
    let mut scene = Scene::new(device, queue);
    test_support::add_static(device, queue, &mut scene, ground);
    let cube = scene
        .add_asset(device, queue, test_support::cube())
        .unwrap()
        .model;
    for block in blocks {
        let state = InstanceState {
            pose: Mat4::from_scale_rotation_translation(
                block.half * 2.,
                Quat::IDENTITY,
                block.centre,
            ),
            ..InstanceState::new(cube)
        };
        scene
            .add_instance(device, queue, state, block.mobility)
            .unwrap();
    }
    let lights = lights
        .iter()
        .map(|&light| scene.add_light(device, queue, light).unwrap())
        .collect();
    (scene, lights)
}

/// A camera at `eye` looking at `target` over an output of `size`.
fn camera(eye: Vec3, target: Vec3, size: [u32; 2]) -> Camera {
    Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y),
        projection: crate::perspective(0.9, size[0] as f32 / size[1] as f32, 0.1),
        eye,
    }
}

/// A frame's input: `camera`, a black backdrop and no ambient light, and
/// `directional`.
fn input(camera: Camera, directional: Option<DirectionalLight>) -> FrameInput {
    let mut input = FrameInput::new(camera);
    input.backdrop = Backdrop::Color([0.; 3]);
    input.hemisphere_light.intensity = 0.;
    input.diffuse_environment.intensity = 0.;
    input.reflection_environment.intensity = 0.;
    input.directional_lights[0] = directional;
    input
}

/// What one frame left: its depth, its lit colour's red, the shadow mask's
/// bytes with its slot table, and the trace's hits (each 8×4 tile's mask
/// of the tracing texels whose ray toward each slot's light was clear, 16
/// bytes a tile, a layer a word of the slot table), where the stage ran.
struct Observed {
    size: [u32; 2],
    depth: Vec<f32>,
    red: Vec<f32>,
    mask: Option<(Vec<u8>, ShadowMaskSlots)>,
    hits: Vec<u8>,
}

impl Observed {
    /// Slot `slot`'s visibility at `pixel`, as a byte.
    fn mask(&self, slot: usize, [x, y]: [u32; 2]) -> u8 {
        let (bytes, _) = self.mask.as_ref().expect("the ray-traced shadow stage ran");
        let [width, height] = self.size.map(|side| side as usize);
        let (layer, channel) = (slot / 4, slot % 4);
        bytes[((layer * height + y as usize) * width + x as usize) * 4 + channel]
    }

    /// Whether the trace's ray from tracing texel `pixel / 2` toward slot
    /// `slot`'s light was clear: the bit the trace gathers for the
    /// denoiser's tile classification (traced_trace.wgsl, lane
    /// (y % 4) · 8 + x % 8 of its 8×4 tile), its own result, which no
    /// filter has touched, cast in this frame from one pixel of its block's
    /// surface, which turns over the block's pixels frame by frame
    /// (traced_trace.wgsl `traced_block_turn`; from the pixel the texel
    /// stands for, 2q on a block of one surface, in a restart's frame).
    fn hit(&self, slot: usize, pixel: [u32; 2]) -> bool {
        hit(&self.hits, self.size, slot, pixel)
    }

    /// How many pixels hold another visibility in slot `slot` than `other`
    /// holds in its slot `other_slot`.
    fn differing(&self, slot: usize, other: &Observed, other_slot: usize) -> usize {
        let [width, height] = self.size;
        (0..height)
            .flat_map(|y| (0..width).map(move |x| [x, y]))
            .filter(|&pixel| self.mask(slot, pixel) != other.mask(other_slot, pixel))
            .count()
    }

    /// The slot that holds `key`.
    fn slot(&self, key: u32) -> usize {
        let (_, table) = self.mask.as_ref().expect("the ray-traced shadow stage ran");
        let keys: Vec<u32> = table.lights.iter().flatten().copied().collect();
        keys.iter()
            .position(|&held| held == key)
            .unwrap_or_else(|| panic!("no slot holds {key}: {keys:?}"))
    }

    /// The world position the depth puts at the centre of `pixel`, under
    /// `camera`'s unjittered view-projection, in f64; none where nothing
    /// was drawn.
    fn position(&self, camera: &Camera, [x, y]: [u32; 2]) -> Option<DVec3> {
        let [width, height] = self.size;
        let z = self.depth[(y * width + x) as usize];
        if z <= 0. {
            return None;
        }
        let inverse = (camera.projection.as_dmat4() * camera.view.as_dmat4()).inverse();
        let uv = [
            (f64::from(x) + 0.5) / f64::from(width),
            (f64::from(y) + 0.5) / f64::from(height),
        ];
        let h: DVec4 =
            inverse * DVec4::new(uv[0] * 2. - 1., (1. - uv[1]) * 2. - 1., f64::from(z), 1.);
        Some(h.truncate() / h.w)
    }
}

/// `Observed::hit` of a frame of render size `size` whose hits are `hits`.
fn hit(hits: &[u8], size: [u32; 2], slot: usize, [x, y]: [u32; 2]) -> bool {
    let [x, y] = [x / 2, y / 2];
    let [reduced_x, reduced_y] = size.map(|side| side.div_ceil(2) as usize);
    let [tiles_x, tiles_y] = [reduced_x.div_ceil(8), reduced_y.div_ceil(4)];
    let (layer, channel) = (slot / 4, slot % 4);
    let (tile_x, tile_y) = (x as usize / 8, y as usize / 4);
    let at = ((layer * tiles_y + tile_y) * tiles_x + tile_x) * 16 + channel * 4;
    let mask = u32::from_le_bytes(hits[at..at + 4].try_into().unwrap());
    (mask >> ((y % 4) * 8 + x % 8)) & 1 != 0
}

/// Renders `input` of `scene` with `settings` and reads what it left.
fn render(
    gpu: (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
) -> Observed {
    advance(gpu, renderer, scene, input, settings);
    let (device, queue) = gpu;
    let size = renderer.view.render_size();
    let depth = test_support::read(device, queue, renderer.targets().depth.texture(), 4)
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    let red = test_support::read(device, queue, renderer.targets().color.texture(), 8)
        .chunks_exact(8)
        .map(test_support::half)
        .collect();
    let mask = renderer
        .traced_shadows()
        .map(|(mask, table)| (test_support::read(device, queue, mask.texture(), 4), table));
    let hits = renderer
        .traced_shadow_hits()
        .map(|hits| test_support::read(device, queue, hits.texture(), 16))
        .unwrap_or_default();
    Observed {
        size,
        depth,
        red,
        mask,
        hits,
    }
}

/// Renders `input` of `scene` with `settings`, reading nothing back.
fn advance(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    renderer: &mut TestRenderer,
    scene: &mut Scene,
    input: &FrameInput,
    settings: &Settings,
) {
    let size = renderer.view.render_size();
    let output = crate::view::targets::target(
        device,
        "ray-traced shadow frames",
        size,
        crate::shading::gbuffer::COLOR,
    );
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder = device.create_command_encoder(&Default::default());
    renderer.render(
        device,
        queue,
        &mut encoder,
        scene,
        input,
        settings,
        &output,
        None,
    );
    queue.submit([encoder.finish()]);
    renderer.finish_frame(scene);
    let error = pollster::block_on(validation.pop());
    assert!(error.is_none(), "{error:?}");
    // A candidate program the device fails to compile falls back to the
    // baseline, which would pass these frames unseen.
    assert_eq!(renderer.ray_tracing_error(), None);
}

/// Three faint casting lights about `eye`, whose ranges hold the camera so
/// that they cover the whole view and outrank the lights a test watches,
/// which then take slots 4 and on, in the slot table's second word and later.
fn decoys(eye: Vec3) -> [Light; 3] {
    [-1., 0., 1.].map(|offset| Light {
        position: eye + Vec3::new(offset, 0.5, 0.),
        intensity: 1e-3,
        range: 40.,
        casts_shadow: true,
        ..Light::default()
    })
}

/// The tracing texels of `decisions` (by their full-resolution pixel 2q)
/// whose decision every texel within `reach` texels shares, each of them a
/// decided floor texel: the texels the denoiser's filters (7 texels) and
/// neighbourhood (8) see as uniform, which it leaves 0 or 1.
fn interior(decisions: &std::collections::HashMap<[u32; 2], bool>, reach: i32) -> Vec<[u32; 2]> {
    // Each decision's count over the texel grid, as summed-area tables, so
    // that a window's count is four lookups.
    let [width, height] = decisions
        .keys()
        .fold([0, 0], |[w, h], &[x, y]| {
            [w.max(x / 2 + 1), h.max(y / 2 + 1)]
        })
        .map(|side| side as usize);
    let stride = width + 1;
    let mut sums = [
        vec![0u32; stride * (height + 1)],
        vec![0u32; stride * (height + 1)],
    ];
    for (&[x, y], &decided) in decisions {
        sums[usize::from(decided)][(y as usize / 2 + 1) * stride + x as usize / 2 + 1] = 1;
    }
    for table in &mut sums {
        for y in 1..=height {
            for x in 1..=width {
                table[y * stride + x] += table[(y - 1) * stride + x] + table[y * stride + x - 1]
                    - table[(y - 1) * stride + x - 1];
            }
        }
    }
    let reach = reach as usize;
    let side = 2 * reach + 1;
    decisions
        .iter()
        .filter(|&(&[x, y], &decided)| {
            let [x, y] = [x as usize / 2, y as usize / 2];
            if x < reach || y < reach || x + reach >= width || y + reach >= height {
                return false;
            }
            let table = &sums[usize::from(decided)];
            let [left, top, right, bottom] = [x - reach, y - reach, x + reach + 1, y + reach + 1];
            let count = table[bottom * stride + right] + table[top * stride + left]
                - table[top * stride + right]
                - table[bottom * stride + left];
            count as usize == side * side
        })
        .map(|(&pixel, _)| pixel)
        .collect()
}

/// The denoiser's reach in tracing texels: its local neighbourhood's
/// radius, beyond its filters' 1 + 2 + 4.
const DENOISER_REACH: i32 = 8;

/// The frames of the trace's turn: each frame a texel's rays leave another
/// pixel of its 2×2 block, and in every fourth frame from a restart the
/// pixel a restart's leave (traced_trace.wgsl `TRACED_BLOCK_TURN`, the
/// register's S-37). A slot restarted alone holds exactly what a camera
/// cut's frame holds only where its frame is such a frame.
const TURN: usize = 4;

/// How many tracing texels the denoiser took slot `slot`'s previous
/// moments at in the last frame: those whose temporal sample count, which
/// a texel whose history is rejected or restarted restarts at 1 and a
/// damper only lowers (`FFX_DNSR_Shadows_TileClassification`), exceeds 1.
fn carried(gpu: (&wgpu::Device, &wgpu::Queue), renderer: &TestRenderer, slot: usize) -> usize {
    sample_counts(gpu, renderer, slot)
        .into_iter()
        .filter(|&count| count > 1.)
        .count()
}

/// Each tracing texel's temporal sample count of slot `slot` the denoiser
/// left in the last frame (`carried`), by rows.
fn sample_counts(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    renderer: &TestRenderer,
    slot: usize,
) -> Vec<f32> {
    let moments = renderer
        .traced_shadow_moments(slot / 4)
        .expect("the stage ran and the slot's word holds a light");
    let size = moments.texture().size();
    let texels = (size.width * size.height) as usize;
    // A layer a moment (mean, variance, count), a slot of the word a
    // channel, in half floats: the counts' layer, the slot's channel.
    const COUNT: usize = 2;
    let channel = 2 * (slot % 4);
    test_support::read(device, queue, moments.texture(), 8)
        [texels * 8 * COUNT..texels * 8 * (COUNT + 1)]
        .chunks_exact(8)
        .map(|texel| test_support::half(&texel[channel..channel + 2]))
        .collect()
}

/// The floor pixels of tracing texels: each full-resolution pixel 2q the
/// trace and the mask share, with the world position its depth gives, on
/// the floor (height 0), of the blocks whose four pixels all show the
/// floor. Such a block's texel stands for its even pixel whatever else the
/// scene holds; a block that also shows a feature the even pixels miss
/// gives its texel to that feature and leaves its even pixel to the
/// upsample's search of the blocks about it (traced_texel_pixel), which
/// is no texel of its own.
fn floor_texels(observed: &Observed, camera: &Camera) -> Vec<([u32; 2], DVec3)> {
    let [width, height] = observed.size;
    let on_floor = |pixel: [u32; 2]| {
        observed
            .position(camera, pixel)
            .filter(|position| position.y.abs() < 1e-3)
    };
    (0..height)
        .step_by(2)
        .flat_map(|y| (0..width).step_by(2).map(move |x| [x, y]))
        .filter_map(|[x, y]| {
            let position = on_floor([x, y])?;
            [[x + 1, y], [x, y + 1], [x + 1, y + 1]]
                .into_iter()
                .filter(|&[bx, by]| bx < width && by < height)
                .all(|pixel| on_floor(pixel).is_some())
                .then_some(([x, y], position))
        })
        .collect()
}

/// The floor positions of the four pixels of the block whose even pixel is
/// `pixel`, x then y, as `Observed::position` gives them; none where one
/// shows anything else or lies beyond the render size.
fn block_floor(observed: &Observed, camera: &Camera, [x, y]: [u32; 2]) -> Option<[DVec3; 4]> {
    let mut positions = [DVec3::ZERO; 4];
    for (index, position) in (0u32..).zip(&mut positions) {
        let pixel = [x + index % 2, y + index / 2];
        if pixel[0] >= observed.size[0] || pixel[1] >= observed.size[1] {
            return None;
        }
        *position = observed
            .position(camera, pixel)
            .filter(|position| position.y.abs() < 1e-3)?;
    }
    Some(positions)
}

/// The oracle's visibility of `light` from the floor at `position`: none
/// where it does not reach it (out of range or outside a spot's cone, as
/// light_reach.wgsl decides) or the arithmetic cannot decide; otherwise
/// whether `blocks` leave the segment to the light's position clear.
fn local_visibility(light: &Light, position: DVec3, blocks: &[Block]) -> Option<Option<bool>> {
    let to_light = light.position.as_dvec3() - position;
    let distance = to_light.length();
    let direction = to_light / distance;
    let range = f64::from(light.range);
    if (distance - range).abs() < 1e-3 {
        return None;
    }
    let mut reached = distance < range && direction.y > 0.;
    if let LightShape::Spot {
        direction: spot,
        outer_angle,
        ..
    } = light.shape
    {
        let cosine = spot.as_dvec3().normalize().dot(-direction);
        let outer = f64::from(outer_angle).cos();
        if (cosine - outer).abs() < 1e-3 {
            return None;
        }
        reached &= cosine > outer;
    }
    if !reached {
        return Some(None);
    }
    occluded(blocks, position, direction, (0.01, distance)).map(|occluded| Some(!occluded))
}

// Every slot held, over a turn of four frames: the sun, three decoys that
// outrank the rest for slots 1 to 3, then a point light, a spot light and
// ten spot lights in a ring about the first block, in slots 4 to 15, each
// casting its shadow its own way, through a camera cut and then still
// frames. Plausible defects: the trace reading another pixel's depth or
// normal than the one its rays leave, a turn that leaves a pixel of a
// block out or takes one twice, the visibility of one light written into another's
// slot or another slot's tile word or layer, a word's denoiser chain
// reading another word's tiles or writing another word of the denoised
// visibility, the upsample taking one word or layer from another's, the
// denoiser's tiles or filters scrambling a slot away from its shadows'
// edges, rays toward the wrong end (a light's direction reversed), rays
// meeting the receiver's own face, rays that ignore static or moving
// instances, a light's slot naming another light, rays toward a light that
// does not reach the receiver (beyond its range or a spot's cone), and the
// upsample fetching other texels than those about a pixel. The oracle is
// the boxes' geometry in f64, the slab test from each floor pixel's
// position (its depth reconstructed in f64) toward each light, beside its
// reach: a light that does not reach the floor leaves no visibility there.
// The trace's own hits are the oracle's: in the cut's frame at every
// texel's even pixel it decides, whose rays a restart casts; over the turn,
// at every texel whose block's four pixels it decides, as many clear as it
// lights of them, each pixel's rays cast once. The mask, which the denoiser
// filters, is the oracle's away from the shadows' edges in every frame.
#[test]
fn the_mask_matches_a_cpu_oracle_of_occlusion() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let blocks = [
        Block::new(
            Vec3::new(0., 1.4, 0.),
            Vec3::new(0.7, 0.25, 0.5),
            Mobility::Static,
        ),
        Block::new(
            Vec3::new(-1.6, 2., -1.5),
            Vec3::splat(0.4),
            Mobility::Moving,
        ),
        Block::new(
            Vec3::new(2.4, 2.5, -1.3),
            Vec3::new(0.3, 0.2, 0.3),
            Mobility::Static,
        ),
        // Above the local lights: a broad shadow of the sun alone on the
        // floor before the other blocks, in full view, whose inside lies
        // beyond the denoiser's reach from its edges.
        Block::new(
            Vec3::new(-3.9, 5.5, 2.35),
            Vec3::new(3., 0.05, 1.75),
            Mobility::Static,
        ),
    ];
    // Hard lights: rays end at their centres and directions.
    let point = Light {
        position: Vec3::new(-2., 4., 1.),
        shape: LightShape::Point { radius: 0. },
        intensity: 50.,
        range: 9.,
        casts_shadow: true,
        ..Light::default()
    };
    let spot = Light {
        position: Vec3::new(2.5, 5., -1.),
        shape: LightShape::Spot {
            direction: Vec3::new(0., -1., 0.1),
            inner_angle: 0.3,
            outer_angle: 0.45,
            radius: 0.,
        },
        intensity: 80.,
        range: 15.,
        casts_shadow: true,
        ..Light::default()
    };
    let eye = Vec3::new(0., 10., 8.);
    let decoys = decoys(eye);
    let ringed = RT_SHADOW_LIGHTS - 1 - decoys.len() - 2;
    let ring = (0..ringed).map(|index| {
        let angle = index as f32 / ringed as f32 * std::f32::consts::TAU;
        let position = Vec3::new(3.2 * angle.cos(), 4.5, 3.2 * angle.sin());
        Light {
            position,
            shape: LightShape::Spot {
                direction: blocks[0].centre - position,
                inner_angle: 0.5,
                outer_angle: 0.7,
                radius: 0.,
            },
            intensity: 20.,
            range: 12.,
            casts_shadow: true,
            ..Light::default()
        }
    });
    let lights: Vec<Light> = [point, spot].into_iter().chain(ring).collect();
    let all: Vec<Light> = decoys
        .iter()
        .copied()
        .chain(lights.iter().copied())
        .collect();
    let (mut scene, ids) = scene(gpu, 8., &blocks, &all);
    let sun = DirectionalLight {
        direction: Vec3::new(0.35, -1., 0.25),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let size = [256, 192];
    let camera = camera(eye, Vec3::new(0., 0., -0.5), size);
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera, Some(sun));
    let to_sun = -sun.direction.as_dvec3().normalize();
    // Each light's visibility from a floor position, the sun first: none
    // where the oracle does not decide it.
    let visible = |light: usize, position: DVec3| match light {
        0 => occluded(&blocks, position, to_sun, (0.01, f64::from(f32::MAX))).map(|o| !o),
        _ => local_visibility(&lights[light - 1], position, &blocks)
            .map(|visible| visible == Some(true)),
    };
    // Over the turn, by light and floor texel: how many of its frames'
    // rays were clear.
    let mut turn: std::collections::HashMap<(usize, [u32; 2]), usize> = Default::default();
    let mut last = None;
    for index in 0..TURN {
        let cut = index == 0;
        let frame = if cut {
            "cut".to_owned()
        } else {
            format!("still {index}")
        };
        input.camera_cut = cut;
        let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
        assert!(renderer.ray_traced_shadows_in_effect(&settings, &settings, &scene));
        let mut held: Vec<usize> = std::iter::once(SHADOW_MASK_DIRECTIONAL)
            .chain(ids.iter().map(|id| id.index() as u32))
            .map(|key| observed.slot(key))
            .collect();
        held.sort_unstable();
        assert_eq!(
            held,
            (0..RT_SHADOW_LIGHTS).collect::<Vec<_>>(),
            "every slot holds one light"
        );
        let sun_slot = observed.slot(SHADOW_MASK_DIRECTIONAL);
        assert_eq!(sun_slot, 0, "the directional light holds slot 0");
        let slots: Vec<usize> = ids[decoys.len()..]
            .iter()
            .map(|id| observed.slot(id.index() as u32))
            .collect();
        assert!(
            slots.iter().all(|&slot| slot >= 4),
            "the decoys outrank the checked lights: {slots:?}"
        );
        let texels = floor_texels(&observed, &camera);
        let mut decided = vec![[0; 2]; slots.len()];
        // Each light's decisions, the sun first.
        let mut decisions = vec![std::collections::HashMap::new(); 1 + slots.len()];
        let held = std::iter::once(sun_slot).chain(slots.iter().copied());
        for (light, slot) in held.enumerate() {
            for &(pixel, position) in &texels {
                *turn.entry((light, pixel)).or_default() += usize::from(observed.hit(slot, pixel));
                let Some(visible) = visible(light, position) else {
                    continue;
                };
                decisions[light].insert(pixel, visible);
                if light == 0 || !cut {
                    continue;
                }
                assert_eq!(
                    observed.hit(slot, pixel),
                    visible,
                    "frame {frame}: light {}'s ray from slot {slot} at {pixel:?} ({position:?})",
                    light - 1,
                );
                decided[light - 1][usize::from(visible)] += 1;
            }
        }
        if cut {
            for (light, [shadowed, lit]) in decided.into_iter().enumerate() {
                assert!(
                    shadowed > 20 && lit > 20,
                    "frame {frame}: light {light}: only {shadowed} shadowed and {lit} lit floor texels decided of {}",
                    texels.len()
                );
            }
        }
        // Each word's texels beyond the denoiser's reach of its lights'
        // edges, shadowed and lit.
        let mut words = [[0; 2]; 4];
        let held = std::iter::once(sun_slot).chain(slots.iter().copied());
        for (light, (slot, decisions)) in held.zip(&decisions).enumerate() {
            let mut inside = [0; 2];
            for pixel in interior(decisions, DENOISER_REACH) {
                let visible = decisions[&pixel];
                assert_eq!(
                    observed.mask(slot, pixel),
                    if visible { 255 } else { 0 },
                    "frame {frame}: light {light} (0 the sun) in slot {slot} at {pixel:?}: the oracle says {visible}"
                );
                inside[usize::from(visible)] += 1;
            }
            let [shadowed, lit] = inside;
            assert!(
                shadowed + lit > 20,
                "frame {frame}: light {light} (0 the sun): only {shadowed} shadowed and {lit} lit floor texels beyond the denoiser's reach of the edges"
            );
            words[slot / 4][0] += shadowed;
            words[slot / 4][1] += lit;
        }
        for (word, [shadowed, lit]) in words.into_iter().enumerate() {
            assert!(
                shadowed > 20 && lit > 20,
                "frame {frame}: word {word}: only {shadowed} shadowed and {lit} lit floor texels beyond the denoiser's reach of the edges"
            );
        }
        last = Some(observed);
    }
    // Over the turn, each texel's rays left each pixel of its block once:
    // at each local light's texels whose four pixels the oracle decides, as
    // many were clear as it lights of them. Those it lights in part lie on
    // the shadows' edges, where one pixel of a block sampled in every frame
    // gives all or none.
    let last = last.expect("a turn of frames");
    let mut edges = 0;
    for &(pixel, _) in &floor_texels(&last, &camera) {
        let Some(positions) = block_floor(&last, &camera, pixel) else {
            continue;
        };
        for light in 1..1 + lights.len() {
            let Some(lit) = positions
                .iter()
                .map(|&position| visible(light, position).map(usize::from))
                .sum::<Option<usize>>()
            else {
                continue;
            };
            assert_eq!(
                turn[&(light, pixel)],
                lit,
                "light {}: the texel of {pixel:?} cast {} clear rays in a turn, where the oracle lights {lit} of its block's pixels",
                light - 1,
                turn[&(light, pixel)],
            );
            edges += usize::from(lit % TURN != 0);
        }
    }
    assert!(
        edges > 200,
        "only {edges} texels' blocks lie across an edge"
    );
}

/// One frame of the slab scene (`slab_frames`): its label, and for each of
/// its lights, the sun first, the slot that holds it and the oracle's
/// decision at each floor texel it decides.
struct SlabFrame {
    label: String,
    observed: Observed,
    lights: Vec<(usize, std::collections::HashMap<[u32; 2], bool>)>,
}

/// The sun (hard, from the side) and, where `local`, three hard point
/// lights, each casting one slab's shadow toward its own side of the floor,
/// so any two of them disagree at thousands of texels, at ray-traced shadow
/// quality `quality`, seen from straight above through a camera cut and
/// then a still frame. With the local lights they hold slots 0 to 3, the
/// slot table's first word.
fn slab_frames(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    quality: settings::RayTracedShadowQuality,
    local: bool,
) -> Vec<SlabFrame> {
    let gpu = (device, queue);
    let slab = Block::new(
        Vec3::new(0., 3., 0.),
        Vec3::new(1.5, 0.05, 1.5),
        Mobility::Static,
    );
    // Above the slab's three sides the sun's shadow leaves.
    let lights = [
        Vec3::new(-3., 6., 0.),
        Vec3::new(0., 6., 3.),
        Vec3::new(0., 6., -3.),
    ]
    .map(|position| Light {
        position,
        shape: LightShape::Point { radius: 0. },
        intensity: 20.,
        range: 20.,
        casts_shadow: true,
        ..Light::default()
    });
    let lights = &lights[..if local { lights.len() } else { 0 }];
    let (mut scene, ids) = scene(gpu, 8., &[slab], lights);
    let sun = DirectionalLight {
        direction: Vec3::new(-1., -1., 0.),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let to_sun = -sun.direction.as_dvec3().normalize();
    // Looking straight down on the slab and the shadows about it.
    let size = [256, 256];
    let eye = Vec3::Y * 12.;
    let camera = Camera {
        view: glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, Vec3::NEG_Z),
        projection: crate::perspective(0.9, 1., 0.1),
        eye,
    };
    let settings = Settings {
        ray_traced_shadow_quality: quality,
        ..settings(true)
    };
    let mut renderer = TestRenderer::for_test(device, queue, size, &settings);
    let mut input = input(camera, Some(sun));
    [true, false]
        .into_iter()
        .map(|cut| {
            let label = format!("{quality:?}, {} frame", if cut { "cut" } else { "still" });
            input.camera_cut = cut;
            let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
            let slots: Vec<usize> = std::iter::once(SHADOW_MASK_DIRECTIONAL)
                .chain(ids.iter().map(|id| id.index() as u32))
                .map(|key| observed.slot(key))
                .collect();
            let mut held = slots.clone();
            held.sort_unstable();
            assert_eq!(
                held,
                (0..slots.len()).collect::<Vec<_>>(),
                "{label}: the lights hold the first slots"
            );
            let texels = floor_texels(&observed, &camera);
            let lights = slots
                .into_iter()
                .enumerate()
                .map(|(light, slot)| {
                    let decisions = texels
                        .iter()
                        .filter_map(|&(pixel, position)| {
                            let visible = match light {
                                0 => {
                                    occluded(&[slab], position, to_sun, (0.01, f64::from(f32::MAX)))
                                        .map(|occluded| !occluded)
                                }
                                _ => local_visibility(&lights[light - 1], position, &[slab])
                                    .flatten(),
                            };
                            Some((pixel, visible?))
                        })
                        .collect();
                    (slot, decisions)
                })
                .collect();
            SlabFrame {
                label,
                observed,
                lights,
            }
        })
        .collect()
}

// Plausible defects: the denoiser's passes mixing the slots they take a
// lane each: a slot's mean and variance packed into or unpacked from
// another's word of the scratch, a tile's metadata (cleared, all lit)
// written or read for another lane, or a slot's tile mask or result put in
// another's byte; and, where it filters slot 0 alone (at Low, and at High
// where no local light holds a denoised slot), its one lane reading or
// writing another channel than slot 0's, or a chain of passes that loses a
// pass's result or leaves a cleared tile's unwritten. The oracle is the
// slab's geometry in f64, the slab test from each floor texel's position
// toward each light: beyond the denoiser's reach of a shadow's edges each
// denoised slot holds the oracle's 0 or 1, in the first frame and with
// history, at High with every denoised slot held, at High with the sun's
// alone, and at Low.
#[test]
fn every_denoised_slot_matches_a_cpu_oracle_away_from_its_edges() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    use settings::RayTracedShadowQuality::{High, Low};
    for (quality, local) in [(High, true), (High, false), (Low, true)] {
        for frame in slab_frames((&device, &queue), quality, local) {
            for (light, (slot, decisions)) in frame.lights.iter().enumerate() {
                let mut decided = [0; 2];
                for pixel in interior(decisions, DENOISER_REACH) {
                    let visible = decisions[&pixel];
                    assert_eq!(
                        frame.observed.mask(*slot, pixel),
                        if visible { 255 } else { 0 },
                        "{}: light {light} in slot {slot} at {pixel:?}: the oracle says {visible}",
                        frame.label
                    );
                    decided[usize::from(visible)] += 1;
                }
                let [shadowed, lit] = decided;
                assert!(
                    shadowed > 20 && lit > 20,
                    "{}: light {light}: only {shadowed} shadowed and {lit} lit texels beyond the denoiser's reach of the edges",
                    frame.label
                );
            }
        }
    }
}

// Plausible defects: `Settings::ray_traced_shadow_quality` not reaching
// the stage, so that Low filters as High does, or a quality that leaves
// its local lights unfiltered. The oracle is the slab's geometry in f64
// and AMD's denoiser's documented treatment of a hard edge: its first
// frames boost the variance its filters blur by
// (`ffx_denoiser_shadows_tileclassification.h` 380–405), so that texels
// about every filtered hard shadow's edges hold neither the oracle's 0 nor
// its 1, and each pass widens that band by its step (1, 2, then 4
// texels), so High's third pass leaves more such texels than Low's two.
#[test]
fn the_quality_decides_how_far_the_denoiser_filters() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    use settings::RayTracedShadowQuality::{High, Low};
    let [high, low] = [High, Low].map(|quality| {
        slab_frames((&device, &queue), quality, true)
            .into_iter()
            .map(|frame| {
                // The local lights, after the sun: how many texels the
                // oracle decides hold neither its 0 nor its 1.
                frame.lights[1..]
                    .iter()
                    .enumerate()
                    .map(|(light, (slot, decisions))| {
                        let mut counts = [0; 2];
                        for (&pixel, &visible) in decisions {
                            let value = frame.observed.mask(*slot, pixel);
                            counts[usize::from(value == if visible { 255 } else { 0 })] += 1;
                        }
                        let [inexact, exact] = counts;
                        assert!(
                            exact > 1000 && inexact > 20,
                            "{}: light {light} in slot {slot} differs from the oracle at {inexact} texels about its edges and matches it at {exact}",
                            frame.label
                        );
                        inexact
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    });
    for (frame, (high, low)) in high.iter().zip(&low).enumerate() {
        for (light, (high, low)) in high.iter().zip(low).enumerate() {
            assert!(
                high > low,
                "frame {frame}: light {light}: High filters {high} texels about its edges, Low {low}"
            );
        }
    }
}

/// The lit colour's red over the floor pixels of tracing texels where the
/// oracle `visible` decides a light's visibility (Some), with ray-traced
/// shadows and without: (pixel, decided visibility, red with, red
/// without).
fn lit_with_and_without(
    gpu: (&wgpu::Device, &wgpu::Queue),
    (scene, input): (&mut Scene, &FrameInput),
    size: [u32; 2],
    visible: impl Fn(DVec3) -> Option<bool>,
) -> Vec<([u32; 2], bool, f32, f32)> {
    let frames: Vec<_> = [true, false]
        .map(|traced| {
            let settings = settings(traced);
            let mut renderer = TestRenderer::for_test(gpu.0, gpu.1, size, &settings);
            let observed = render(gpu, &mut renderer, scene, input, &settings);
            assert_eq!(observed.mask.is_some(), traced);
            observed
        })
        .into();
    floor_texels(&frames[0], &input.camera)
        .into_iter()
        .filter_map(|([x, y], position)| {
            let at = (y * size[0] + x) as usize;
            visible(position).map(|visible| ([x, y], visible, frames[0].red[at], frames[1].red[at]))
        })
        .collect()
}

/// Asserts that ray-traced shadows darken the `samples` the oracle shadows
/// and leave the lit ones as the maps light them, which leave every one lit,
/// away from the shadows' edges, which the denoiser filters.
fn assert_rays_alone_shadow(samples: &[([u32; 2], bool, f32, f32)], label: &str) {
    let decisions = samples
        .iter()
        .map(|&(pixel, visible, _, _)| (pixel, visible))
        .collect();
    let inside: std::collections::HashSet<_> =
        interior(&decisions, DENOISER_REACH).into_iter().collect();
    let samples: Vec<_> = samples
        .iter()
        .filter(|sample| inside.contains(&sample.0))
        .map(|&(_, visible, with, without)| (visible, with, without))
        .collect();
    let shadowed: Vec<_> = samples.iter().filter(|sample| !sample.0).collect();
    let lit: Vec<_> = samples.iter().filter(|sample| sample.0).collect();
    assert!(
        shadowed.len() > 20 && lit.len() > 20,
        "{label}: {} shadowed and {} lit samples",
        shadowed.len(),
        lit.len()
    );
    for &&(_, with, without) in &shadowed {
        assert!(
            without > 0.05 && with < without * 0.05,
            "{label}: a shadowed pixel is {with} with rays and {without} with the maps"
        );
    }
    for &&(_, with, without) in &lit {
        assert!(
            without > 0.05 && (with - without).abs() <= without * 0.02,
            "{label}: a lit pixel is {with} with rays and {without} with the maps"
        );
    }
}

// Plausible defects: the lighting pass composing the provider that holds no
// slot, binding another mask or slot table, looking up a light's slot by
// another key, or reading another layer or channel than its slot's; the
// opaque stage taking its fused form, which binds no mask; and the
// directional light's rays stopping at the cascades' distance. The oracle
// is geometric, where the maps hold no shadow and rays do: a directional
// shadow whose cascades reach 1 m from the camera, while the floor lies
// beyond 7 m; and a point light 1 cm above a double-sided plate, within
// the 2 cm the local-light maps' faces clip at their near plane, while a
// ray from the floor beneath it ends at the light and so meets the plate,
// which covers the rays from the floor's +x half alone.
// With rays, a pixel the oracle shadows is dark and a lit one as the maps
// light it; with the maps, both are lit.
#[test]
fn the_lighting_pass_takes_the_shadows_the_maps_lack_from_the_mask() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [384, 288];
    let camera = camera(Vec3::new(0., 7., 7.), Vec3::ZERO, size);
    // The directional light beyond its cascades: a broad plate whose
    // shadow falls toward the camera, in full view.
    let block = Block::new(
        Vec3::new(0., 4., -2.),
        Vec3::new(3., 0.1, 2.5),
        Mobility::Static,
    );
    let (mut sun_scene, _) = scene(gpu, 8., &[block], &[]);
    let sun = DirectionalLight {
        direction: Vec3::new(0.3, -1., 0.8),
        illuminance: 3.,
        shadow: Some(DirectionalShadow {
            distance: 1.,
            cascades: 1,
        }),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let to_sun = -sun.direction.as_dvec3().normalize();
    let samples = lit_with_and_without(
        gpu,
        (&mut sun_scene, &input(camera, Some(sun))),
        size,
        |position| occluded(&[block], position, to_sun, (0.01, f64::from(f32::MAX))).map(|o| !o),
    );
    assert_rays_alone_shadow(&samples, "directional light beyond its cascades");
    // A point light over a plate within its maps' near plane.
    let light = Light {
        position: Vec3::new(0., 3., 0.),
        shape: LightShape::Point { radius: 0. },
        intensity: 40.,
        range: 10.,
        casts_shadow: true,
        ..Light::default()
    };
    let (mut plate_scene, _) = scene(gpu, 8., &[], &[light]);
    let plate = plate_scene
        .add_asset(&device, &queue, quad(0.3, true))
        .unwrap()
        .model;
    plate_scene
        .add_instance(
            &device,
            &queue,
            InstanceState {
                pose: Mat4::from_scale_rotation_translation(
                    Vec3::new(0.1, 1., 1.),
                    Quat::IDENTITY,
                    Vec3::new(0.03, 2.99, 0.),
                ),
                ..InstanceState::new(plate)
            },
            Mobility::Static,
        )
        .unwrap();
    // The plate for the oracle, thicker than its margin so that its slab
    // decides the rays through it.
    let plate_block = Block::new(
        Vec3::new(0.03, 2.99, 0.),
        Vec3::new(0.03, 0.003, 0.3),
        Mobility::Static,
    );
    let samples = lit_with_and_without(
        gpu,
        (&mut plate_scene, &input(camera, None)),
        size,
        |position| {
            // Beneath the light, where its maps' downward face holds the
            // floor.
            let below = light.position.as_dvec3() - position;
            if below.x.abs().max(below.z.abs()) >= below.y * 0.9 {
                return None;
            }
            local_visibility(&light, position, &[plate_block]).flatten()
        },
    );
    assert_rays_alone_shadow(&samples, "point light over a plate within its near plane");
}

/// A grate of bars 1.2 m above the floor, 0.24 m apart across z, which a
/// light above it stripes onto the floor about every three tracing texels.
fn grate() -> Vec<Block> {
    (-10..=10)
        .map(|bar| {
            Block::new(
                Vec3::new(0., 1.2, bar as f32 * 0.24),
                Vec3::new(3., 0.03, 0.06),
                Mobility::Static,
            )
        })
        .collect()
}

// Plausible defects: a slot beyond the slot table's first word whose
// light changed keeping its history (the restart bit ignored, or read for
// another word's slot), and a camera cut, a frame without the stage or a
// resize leaving the stage's history in place. The light is held in slot
// 4, the second word's first (decoys hold slots 1 to 3), over a grate
// whose stripes put its shadow's edges, where history shows, across the
// floor. The oracle for a restart is a frame with no history: the camera
// cut's, rendered next with nothing else changed, or for the cut itself a
// fresh renderer's first frame; the lights are hard, so the draws, which
// turn from frame to frame, do not change the trace, and the restarted
// slot holds exactly what that frame holds. A frame that moves the light
// half a stripe without a restart is the control: its history shows
// against the cut after it.
#[test]
fn a_slot_whose_light_changed_and_a_camera_cut_restart_its_history() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let at = |z: f32| Light {
        position: Vec3::new(0., 6., z),
        shape: LightShape::Point { radius: 0. },
        intensity: 60.,
        range: 20.,
        casts_shadow: true,
        ..Light::default()
    };
    let eye = Vec3::new(0., 9., 3.);
    let [one, two, three] = decoys(eye);
    let (mut scene, ids) = scene(gpu, 6., &grate(), &[one, two, three, at(-0.3)]);
    let first = ids[3];
    let camera = camera(eye, Vec3::ZERO, size);
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let frame = |renderer: &mut TestRenderer, scene: &mut Scene, cut: bool, settings: &Settings| {
        let mut input = input(camera, None);
        input.camera_cut = cut;
        render(gpu, renderer, scene, &input, settings)
    };
    frame(&mut renderer, &mut scene, true, &settings);
    let settled = frame(&mut renderer, &mut scene, false, &settings);
    let slot = settled.slot(first.index() as u32);
    assert_eq!(slot, 4, "the decoys outrank the light");
    // The rest of the turn, so that each frame compared with the cut after
    // it casts from the pixels the cut's does.
    for _ in 2..TURN {
        frame(&mut renderer, &mut scene, false, &settings);
    }
    // The control: the light moves half a stripe without a restart, and
    // its history shows.
    scene.set_light(&queue, first, at(0.3)).unwrap();
    let control = frame(&mut renderer, &mut scene, false, &settings);
    let differing = control.differing(
        slot,
        &frame(&mut renderer, &mut scene, true, &settings),
        slot,
    );
    assert!(
        differing > 100,
        "the moved light's history shows at only {differing} pixels"
    );
    for _ in 1..TURN {
        frame(&mut renderer, &mut scene, false, &settings);
    }
    // Reuse the GPU key for a new light. The denoiser must distinguish
    // its identity even though the key and slot are unchanged.
    scene.remove_light(first).unwrap();
    let second = scene.add_light(&device, &queue, at(-0.3)).unwrap();
    assert_eq!(first.index(), second.index());
    let changed = frame(&mut renderer, &mut scene, false, &settings);
    assert_eq!(
        changed.slot(second.index() as u32),
        slot,
        "the second light takes the first's freed slot"
    );
    let differing = changed.differing(
        slot,
        &frame(&mut renderer, &mut scene, true, &settings),
        slot,
    );
    assert_eq!(
        differing, 0,
        "after its light changed, slot {slot} differs from a camera cut at {differing} pixels"
    );
    // A camera cut restarts every slot, as a renderer with no history has
    // none.
    scene.set_light(&queue, second, at(0.3)).unwrap();
    let cut = frame(&mut renderer, &mut scene, true, &settings);
    let fresh = {
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        render(
            gpu,
            &mut renderer,
            &mut scene,
            &input(camera, None),
            &settings,
        )
    };
    assert_eq!(fresh.slot(second.index() as u32), slot);
    let differing = cut.differing(slot, &fresh, slot);
    assert_eq!(
        differing, 0,
        "after a camera cut, slot {slot} differs from a fresh renderer's at {differing} pixels"
    );
    // A frame without the stage restarts it: the maps shadow that frame,
    // and the next, with the light moved back, holds no history.
    let maps = Settings {
        ray_traced_shadows: false,
        ..settings
    };
    assert!(
        frame(&mut renderer, &mut scene, false, &maps)
            .mask
            .is_none()
    );
    scene.set_light(&queue, second, at(-0.3)).unwrap();
    let resumed = frame(&mut renderer, &mut scene, false, &settings);
    let differing = resumed.differing(
        slot,
        &frame(&mut renderer, &mut scene, true, &settings),
        slot,
    );
    assert_eq!(
        differing, 0,
        "after a frame without the stage, slot {slot} differs from a camera cut at {differing} pixels"
    );
    // So does a resize, which reallocates its targets.
    scene.set_light(&queue, second, at(0.3)).unwrap();
    renderer.view.resize(&device, [120, 120], 1., &settings);
    let resized = frame(&mut renderer, &mut scene, false, &settings);
    let differing = resized.differing(
        slot,
        &frame(&mut renderer, &mut scene, true, &settings),
        slot,
    );
    assert_eq!(
        differing, 0,
        "after a resize, slot {slot} differs from a camera cut at {differing} pixels"
    );
}

// Plausible defects: a slot's previous moments or history read from
// another slot's lane (the moments' layers transposed, the scratch's lanes
// swapped), a restart bit taken for another lane than its slot's, or a
// slot's restart ignored; in the slot table's first word (the twins in
// slots 1 and 2) and in its second (decoys outrank them: slots 4 and 5).
// The denoiser runs upstream's one-light algorithm in each lane, so the
// oracle for history is a twin: two equal hard lights at one place, in
// two slots of a word, trace alike and so hold alike, frame after frame,
// history and all. The oracle for a restart is the camera cut, which restarts every slot through the
// stage's own reset rather than a slot's bit: the slot a new light took
// holds what it holds in the cut frame after. A frame that moves the
// twins without a restart is the control: it differs from the cut after
// it. The grate's stripes put the shadows' edges, where history shows,
// across the floor.
#[test]
fn a_denoised_slot_keeps_its_light_s_history_and_restarts_alone() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let at = |z: f32, casts_shadow: bool| Light {
        position: Vec3::new(0., 6., z),
        shape: LightShape::Point { radius: 0. },
        intensity: 60.,
        range: 20.,
        casts_shadow,
        ..Light::default()
    };
    let eye = Vec3::new(0., 9., 3.);
    let camera = camera(eye, Vec3::ZERO, size);
    let settings = settings(true);
    for (word, decoys) in [(0, Vec::new()), (1, decoys(eye).to_vec())] {
        let lights: Vec<Light> = decoys
            .iter()
            .copied()
            .chain([at(-0.3, true), at(-0.3, true), at(0.3, false)])
            .collect();
        let (mut scene, ids) = scene(gpu, 6., &grate(), &lights);
        let ids = &ids[decoys.len()..];
        let [first, twin, second] = [ids[0], ids[1], ids[2]].map(|id| id.index() as u32);
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let mut input = input(camera, None);
        let mut frame = |scene: &mut Scene, cut: bool| {
            input.camera_cut = cut;
            render(gpu, &mut renderer, scene, &input, &settings)
        };
        let assert_twins = |observed: &Observed, label: &str| {
            let [one, two] = [first, twin].map(|key| observed.slot(key));
            assert!(
                one / 4 == word && two / 4 == word,
                "{label}: the twins hold slots of word {word}, not {one} and {two}"
            );
            let differing = observed.differing(one, observed, two);
            assert_eq!(
                differing, 0,
                "{label}: the twins in slots {one} and {two} differ at {differing} pixels"
            );
        };
        // A turn of frames, so that each frame compared with the cut after
        // it casts from the pixels the cut's does.
        for index in 0..TURN {
            assert_twins(&frame(&mut scene, index == 0), &format!("frame {index}"));
        }
        // The control: the twins move half a stripe without a restart, and
        // their history shows against the cut after.
        for id in [ids[0], ids[1]] {
            scene.set_light(&queue, id, at(0.3, true)).unwrap();
        }
        let moved = frame(&mut scene, false);
        assert_twins(&moved, "moved");
        let slot = moved.slot(first);
        let differing = moved.differing(slot, &frame(&mut scene, true), slot);
        assert!(
            differing > 100,
            "the moved light's history shows at {differing} pixels"
        );
        for _ in 1..TURN {
            frame(&mut scene, false);
        }
        // The second light takes the first's slot: its history restarts.
        scene.set_light(&queue, ids[0], at(0.3, false)).unwrap();
        scene.set_light(&queue, ids[2], at(-0.3, true)).unwrap();
        let changed = frame(&mut scene, false);
        assert_eq!(
            changed.slot(second),
            slot,
            "the second light takes the first's freed slot"
        );
        let differing = changed.differing(slot, &frame(&mut scene, true), slot);
        assert_eq!(
            differing, 0,
            "after its light changed slot {slot} differs from a camera cut at {differing} pixels"
        );
    }
}

// Plausible defects: a lane of the denoiser reading another lane's
// history or moments (every lane slot 0's, as a `.xxxx` swizzle would
// read it), which the twins above cannot show, since twins' histories
// agree. The oracle is independence itself: two renderers draw the same
// grate, lit by the sun and two local lights in slots 1 and 2,
// through the same frames, except that one turns the sun after the
// history has formed. The local lights' slots must then hold the same
// bytes in both, while the sun's slot, the control, differs: its history
// is what a lane reading slot 0's would take.
#[test]
fn each_denoised_slot_keeps_its_own_history() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let lights = [Vec3::new(0., 6., -0.3), Vec3::new(0.5, 6., 0.4)].map(|position| Light {
        position,
        shape: LightShape::Point { radius: 0. },
        intensity: 60.,
        range: 20.,
        casts_shadow: true,
        ..Light::default()
    });
    let sun = |direction| DirectionalLight {
        direction,
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let camera = camera(Vec3::new(0., 9., 3.), Vec3::ZERO, size);
    let settings = settings(true);
    let mut runs: Vec<_> = (0..2)
        .map(|_| {
            let (scene, ids) = scene(gpu, 6., &grate(), &lights);
            let renderer = TestRenderer::for_test(&device, &queue, size, &settings);
            (scene, ids, renderer)
        })
        .collect();
    let still = Vec3::new(0.3, -1., 0.2);
    let turned = Vec3::new(-0.2, -1., -0.3);
    for (index, cut) in [true, false, false, false, false].into_iter().enumerate() {
        let frames: Vec<Observed> = runs
            .iter_mut()
            .enumerate()
            .map(|(run, (scene, _, renderer))| {
                // The second run turns its sun from the fourth frame.
                let direction = if run == 1 && index >= 3 {
                    turned
                } else {
                    still
                };
                let mut input = input(camera, Some(sun(direction)));
                input.camera_cut = cut;
                render(gpu, renderer, scene, &input, &settings)
            })
            .collect();
        let (_, ids, _) = &runs[0];
        for (light, id) in ids.iter().enumerate() {
            let slot = frames[0].slot(id.index() as u32);
            assert!(
                (1..4).contains(&slot),
                "frame {index}: light {light} holds slot {slot} of the first word"
            );
            let differing = frames[0].differing(slot, &frames[1], slot);
            assert_eq!(
                differing, 0,
                "frame {index}: light {light} in slot {slot} differs at {differing} pixels where only the sun turned"
            );
        }
        if index == 4 {
            let sun_slot = frames[0].slot(SHADOW_MASK_DIRECTIONAL);
            let differing = frames[0].differing(sun_slot, &frames[1], sun_slot);
            assert!(
                differing > 100,
                "the turned sun's slot differs at only {differing} pixels"
            );
        }
    }
}

/// The most two runs' slot 0 may differ by, in 8-bit steps, where one
/// renderer's denoiser filters it in one lane and the other's in four:
/// one step of the stored mask, as the two programs round the same
/// arithmetic apart (the frames of the sun alone in one lane and in four
/// differed by at most one step, #204).
const SHAPE_ROUNDING: u8 = 1;

// Plausible defects: the denoiser's shapes at High keeping slot 0's
// history apart (each shape its own targets, or the one-lane programs
// reading or writing lane 0's history or moments elsewhere than the
// four-lane ones), so that the directional light's shadow restarts or
// takes a stale history whenever a local light enters or leaves slots 1
// to 3; a switch of shape restarting the history; and a slot that joins
// the four-lane shape keeping what its channel held. The oracles: a second
// renderer whose local light casts throughout, so that it never leaves the
// four-lane shape, whose slot 0 the first's matches within the rounding
// the shapes' programs differ by (`SHAPE_ROUNDING`); and, for the joining
// slot, the camera-cut frame after, which restarts every slot. The sun
// moves half a stripe of the grate as the shapes switch, so that a history
// from elsewhere, or none, shows: the control is the reference's sun
// against its cut frame.
#[test]
fn the_directional_light_keeps_its_history_across_the_denoiser_s_shapes() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let light = |casts_shadow| Light {
        position: Vec3::new(0., 6., -0.3),
        shape: LightShape::Point { radius: 0. },
        intensity: 60.,
        range: 20.,
        casts_shadow,
        ..Light::default()
    };
    // The sun's shadow of the grate (bars at 1.2 m, 0.24 m apart) moves
    // half a bar's spacing as its direction's z moves by 0.1.
    let sun = |z: f32| DirectionalLight {
        direction: Vec3::new(0.2, -1., z),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let camera = camera(Vec3::new(0., 9., 3.), Vec3::ZERO, size);
    // High, the default.
    let settings = settings(true);
    // The switching run's light casts in the middle phase alone.
    let (mut switching, ids) = scene(gpu, 6., &grate(), &[light(false)]);
    let (mut reference, _) = scene(gpu, 6., &grate(), &[light(true)]);
    let mut renderers = [(); 2].map(|_| TestRenderer::for_test(&device, &queue, size, &settings));
    let mut frame = |switching: &mut Scene, reference: &mut Scene, z: f32, cut: bool| {
        let mut frame_input = input(camera, Some(sun(z)));
        frame_input.camera_cut = cut;
        let [first, second] = &mut renderers;
        [
            render(gpu, first, switching, &frame_input, &settings),
            render(gpu, second, reference, &frame_input, &settings),
        ]
    };
    let local_held = |observed: &Observed| {
        let (_, table) = observed
            .mask
            .as_ref()
            .expect("the ray-traced shadow stage ran");
        table.lights[0][1..] != [crate::shading::shadow_mask::SHADOW_MASK_EMPTY; 3]
    };
    let assert_together = |[switched, kept]: &[Observed; 2], label: &str, local: bool| {
        assert_eq!(
            local_held(switched),
            local,
            "{label}: the switching run's light holds a denoised slot"
        );
        assert!(
            local_held(kept),
            "{label}: the reference's light holds a denoised slot"
        );
        let [width, height] = switched.size;
        let apart = (0..height)
            .flat_map(|y| (0..width).map(move |x| [x, y]))
            .map(|pixel| switched.mask(0, pixel).abs_diff(kept.mask(0, pixel)))
            .max()
            .unwrap();
        assert!(
            apart <= SHAPE_ROUNDING,
            "{label}: the sun's slot is {apart} steps from the reference's"
        );
    };
    // The sun alone in a denoised slot: one lane, for a turn of frames, so
    // that the frame the light joins in casts from the pixels the cut's
    // after it does.
    for index in 0..TURN {
        let frames = frame(&mut switching, &mut reference, 0., index == 0);
        assert_together(&frames, &format!("one lane, frame {index}"), false);
    }
    // The light casts and takes slot 1, the sun moves: four lanes.
    switching.set_light(&queue, ids[0], light(true)).unwrap();
    let joined = frame(&mut switching, &mut reference, 0.1, false);
    assert_together(&joined, "four lanes, joined", true);
    let cut = frame(&mut switching, &mut reference, 0.1, true);
    let slot = joined[0].slot(ids[0].index() as u32);
    assert_eq!(slot, 1, "the light takes slot 1");
    let differing = joined[0].differing(slot, &cut[0], slot);
    assert_eq!(
        differing, 0,
        "the slot the light joined differs from a camera cut at {differing} pixels"
    );
    // The control: the reference's sun moved without a restart shows its
    // history against the cut.
    let differing = joined[1].differing(0, &cut[1], 0);
    assert!(
        differing > 100,
        "the moved sun's history shows at only {differing} pixels"
    );
    for index in 0..2 {
        let frames = frame(&mut switching, &mut reference, 0.1, false);
        assert_together(&frames, &format!("four lanes, frame {index}"), true);
    }
    // The light stops casting and the sun moves back: one lane again.
    switching.set_light(&queue, ids[0], light(false)).unwrap();
    for index in 0..2 {
        let frames = frame(&mut switching, &mut reference, 0., false);
        assert_together(&frames, &format!("one lane again, frame {index}"), false);
    }
}

// Plausible defects: history reprojected along the motion the wrong way,
// by a scaled or flipped motion, or from the texel beside the nearest, for
// a slot beyond the slot table's first word (slot 4); and the upsample
// fetching other texels for a pixel than those about it, or weighing them
// otherwise than as a bilinear blend of texels at their blocks' centres,
// where each holds its block's mean over a turn (S-37): at the even pixel
// as Wicked's grid of a texel a block's even pixel, or at the nearest. The
// oracle is a camera looking straight down on the grate's stripes, whose
// floor lies at one depth, moved along the floor so that the floor's image
// shifts by exactly two tracing texels: history reprojected right is what
// a renderer that watched the floor from the moved camera throughout
// holds, so the moved frame matches that renderer's second frame exactly,
// away from the columns the shift brings in and the denoiser's reach of
// them and of the edges; history from anywhere else lies across a
// stripe's edge. Its second frame differs from its first, the control:
// history shows. And the floor, at one depth, holds the bilinear blend: with
// texels t at the blocks' centres, pixels 2k − 1 to 2k + 2 along a row or
// a column hold (3t[k−1] + t[k]) / 4, (t[k−1] + 3t[k]) / 4,
// (3t[k] + t[k+1]) / 4 and (t[k] + 3t[k+1]) / 4, so the step between a
// block's two pixels is the mean of the steps across its edges beside
// them, to the stored bytes' rounding, 4 at most; a texel at the even
// pixel halves the step inside and the nearest leaves none.
#[test]
fn history_follows_the_camera_and_odd_pixels_take_the_texels_about_them() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let light = Light {
        position: Vec3::new(0., 6., -0.3),
        shape: LightShape::Point { radius: 0. },
        intensity: 60.,
        range: 20.,
        casts_shadow: true,
        ..Light::default()
    };
    let height = 9.;
    let [one, two, three] = decoys(Vec3::new(0., height, 0.));
    let (mut scene, ids) = scene(gpu, 6., &grate(), &[one, two, three, light]);
    let key = ids[3].index() as u32;
    let fov = 0.9_f32;
    let looking_down = |x: f32| Camera {
        view: glam::camera::rh::view::look_at_mat4(
            Vec3::new(x, height, 0.),
            Vec3::new(x, 0., 0.),
            Vec3::NEG_Z,
        ),
        projection: crate::perspective(fov, 1., 0.1),
        eye: Vec3::new(x, height, 0.),
    };
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(looking_down(0.), None);
    input.camera_cut = true;
    let still = render(gpu, &mut renderer, &mut scene, &input, &settings);
    // The upsample: on the floor, along every row and column, the step
    // inside a block is the mean of those across its edges.
    let slot = still.slot(key);
    let floor = |observed: &Observed, camera: &Camera, [x, y]: [u32; 2]| {
        observed
            .position(camera, [x, y])
            .is_some_and(|position| position.y.abs() < 1e-3)
    };
    let [columns, rows] = size;
    let on_floor: Vec<bool> = (0..rows)
        .flat_map(|y| (0..columns).map(move |x| [x, y]))
        .map(|pixel| floor(&still, &input.camera, pixel))
        .collect();
    // Whether the pixels from `from` to `to`, inclusive, all show the floor.
    let all_floor = |[x0, y0]: [u32; 2], [x1, y1]: [u32; 2]| {
        (y0..=y1).all(|y| (x0..=x1).all(|x| on_floor[(y * columns + x) as usize]))
    };
    let (mut checked, mut across) = (0, 0);
    for y in 2..rows - 2 {
        for x in 2..columns - 2 {
            // The block from (x, y) along x where x is even, and along y
            // where y is.
            if !all_floor([x - 2, y - 2], [x + 2, y + 2]) {
                continue;
            }
            let along = [
                [[x - 1, y], [x, y], [x + 1, y], [x + 2, y]],
                [[y - 1, x], [y, x], [y + 1, x], [y + 2, x]].map(|[a, b]| [b, a]),
            ];
            for (axis, pixels) in along.iter().enumerate() {
                if [x, y][axis] % 2 != 0 {
                    continue;
                }
                let [before, first, second, after] =
                    pixels.map(|pixel| i32::from(still.mask(slot, pixel)));
                let inside = 2 * (second - first);
                let edges = (first - before) + (after - second);
                assert!(
                    (inside - edges).abs() <= 4,
                    "the block of {x}, {y} along {}: {before}, {first}, {second}, {after}",
                    ["x", "y"][axis]
                );
                checked += 1;
                across += usize::from(edges.abs() >= 16);
            }
        }
    }
    assert!(
        checked > 2000 && across > 100,
        "only {checked} floor blocks checked, {across} across a stripe's edge"
    );
    // The camera moves 2 tracing texels (4 pixels) along the floor's image.
    let pixels_per_metre = size[1] as f32 / (2. * height * (fov / 2.).tan());
    let moved = looking_down(4. / pixels_per_metre);
    let mut input = self::input(moved, None);
    input.camera_cut = false;
    let followed = render(gpu, &mut renderer, &mut scene, &input, &settings);
    assert_eq!(followed.slot(key), 4, "the decoys outrank the light");
    let mut watching = TestRenderer::for_test(&device, &queue, size, &settings);
    let [first, second] = [true, false].map(|cut| {
        input.camera_cut = cut;
        render(gpu, &mut watching, &mut scene, &input, &settings)
    });
    let differing = second.differing(slot, &first, slot);
    assert!(
        differing > 100,
        "the watching renderer's history shows at only {differing} pixels"
    );
    // Away from the columns the shift brings in on the right, 4 pixels, and
    // from the left and right edges by the denoiser's reach in each of the
    // two frames the moved one's result comes from: its filters and
    // neighbourhood clamp their reads to the edge's texels, which hold
    // other surfaces in the two.
    let reach = 2 * 2 * DENOISER_REACH as u32;
    let mut compared = 0;
    for y in 0..size[1] {
        for x in reach..size[0] - 4 - reach {
            if !floor(&second, &moved, [x, y]) {
                continue;
            }
            let [moved, watched] = [&followed, &second].map(|observed| observed.mask(slot, [x, y]));
            assert_eq!(
                moved, watched,
                "after the camera moved the slot differs from the watching renderer's at {x}, {y}"
            );
            compared += 1;
        }
    }
    assert!(compared > 2000, "only {compared} floor pixels compared");
}

/// Wicked Engine's get_tangentspace and hemispherepoint_cos in f64: the
/// point of the cosine-weighted unit hemisphere about unit `normal` that
/// `u` and `v` in [0, 1) draw.
fn hemisphere_point(normal: DVec3, u: f64, v: f64) -> DVec3 {
    let helper = if normal.x.abs() > 0.99 {
        DVec3::Z
    } else {
        DVec3::X
    };
    let tangent = normal.cross(helper).normalize();
    let binormal = normal.cross(tangent).normalize();
    let phi = v * std::f64::consts::TAU;
    let cos_theta = (1. - u).sqrt();
    let sin_theta = (1. - cos_theta * cos_theta).sqrt();
    tangent * (phi.cos() * sin_theta) + binormal * (phi.sin() * sin_theta) + normal * cos_theta
}

/// The point of the unit disc about the origin facing along unit `toward`
/// that `u` and `v` draw, as light_surface.wgsl's light_ray_end draws a
/// point or spot light's: the hemisphere's point less its height above the
/// disc.
fn disc_point(toward: DVec3, u: f64, v: f64) -> DVec3 {
    let point = hemisphere_point(toward, u, v);
    point - toward * point.dot(toward)
}

/// The share of the rays toward a light, over a stratified grid of the
/// draws light_surface.wgsl makes, that `blocks` grown by `grow` leave
/// clear from `position`; `ray` gives each draw's direction and length.
fn lit_share(
    blocks: &[Block],
    grow: f64,
    position: DVec3,
    ray: impl Fn(f64, f64) -> (DVec3, f64),
) -> f64 {
    const STRATA: usize = 12;
    let mut clear = 0;
    for i in 0..STRATA {
        for j in 0..STRATA {
            let (u, v) = (
                (i as f64 + 0.5) / STRATA as f64,
                (j as f64 + 0.5) / STRATA as f64,
            );
            let (direction, length) = ray(u, v);
            if !blocks
                .iter()
                .any(|block| block.crosses(grow, position, direction, (0.01, length)))
            {
                clear += 1;
            }
        }
    }
    f64::from(clear) / (STRATA * STRATA) as f64
}

/// Where the oracle puts a floor texel against a light with a size: wholly
/// shadowed, wholly lit, or in the middle of its penumbra (a quarter to
/// three quarters lit); none near those bounds.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Penumbra {
    Umbra,
    Lit,
    Middle,
}

/// The oracle's `Penumbra` of the floor at `position` against a light whose
/// rays `ray` draws, which `blocks` occlude: decided only where growing and
/// shrinking the blocks by `MARGIN` agree.
fn penumbra(
    blocks: &[Block],
    position: DVec3,
    ray: impl Fn(DVec3, f64, f64) -> (DVec3, f64),
) -> Option<Penumbra> {
    // The shrunk blocks occlude no more rays than the grown ones, so a
    // texel the grown ones leave lit needs no other count.
    let least = lit_share(blocks, MARGIN, position, |u, v| ray(position, u, v));
    if least == 1. {
        return Some(Penumbra::Lit);
    }
    let most = lit_share(blocks, -MARGIN, position, |u, v| ray(position, u, v));
    if most == 0. {
        Some(Penumbra::Umbra)
    } else if least > 0.25 && most < 0.75 {
        Some(Penumbra::Middle)
    } else {
        None
    }
}

/// The oracle's `Penumbra` (`penumbra`) of each floor texel of `observed`
/// at its even pixel.
fn penumbrae(
    observed: &Observed,
    camera: &Camera,
    blocks: &[Block],
    ray: impl Fn(DVec3, f64, f64) -> (DVec3, f64),
) -> std::collections::HashMap<[u32; 2], Penumbra> {
    floor_texels(observed, camera)
        .into_iter()
        .filter_map(|(pixel, position)| Some((pixel, penumbra(blocks, position, &ray)?)))
        .collect()
}

/// Asserts that `value` (a visibility as a byte at a floor texel's pixel
/// 2q) holds `penumbrae`: under 0.1 inside the umbra and over 0.9 inside
/// the lit floor (3 texels from either's edge, within which the denoiser
/// filters, and beyond its reach of the frame's edges, whose texels its
/// filters repeat and beyond which its neighbourhood counts shadow), and
/// between in most of the penumbra's middle. Returns how many of the
/// floor's texels hold a visibility between 0.04 and 0.96.
fn assert_penumbrae(
    value: impl Fn([u32; 2]) -> u8,
    penumbrae: &std::collections::HashMap<[u32; 2], Penumbra>,
    label: &str,
) -> usize {
    // The texels beyond the denoiser's reach of the floor's extent, the
    // frame's where the floor fills it.
    let [width, height] = penumbrae.keys().fold([0, 0], |[w, h], &[x, y]| {
        [w.max(x / 2 + 1), h.max(y / 2 + 1)]
    });
    let reach = DENOISER_REACH as u32;
    let away = move |&[x, y]: &[u32; 2]| {
        (reach..width - reach).contains(&(x / 2)) && (reach..height - reach).contains(&(y / 2))
    };
    let inside = |kind: Penumbra| {
        let decisions = penumbrae
            .iter()
            .map(|(&pixel, &penumbra)| (pixel, penumbra == kind))
            .collect();
        interior(&decisions, 3)
            .into_iter()
            .filter(move |pixel| penumbrae[pixel] == kind && away(pixel))
    };
    let umbra: Vec<_> = inside(Penumbra::Umbra).collect();
    let lit: Vec<_> = inside(Penumbra::Lit).collect();
    assert!(
        umbra.len() > 20 && lit.len() > 20,
        "{label}: {} umbra and {} lit texels inside",
        umbra.len(),
        lit.len()
    );
    for pixel in umbra {
        let byte = value(pixel);
        assert!(byte < 26, "{label}: umbra texel {pixel:?} holds {byte}");
    }
    for pixel in lit {
        let byte = value(pixel);
        assert!(byte > 229, "{label}: lit texel {pixel:?} holds {byte}");
    }
    let middle: Vec<_> = penumbrae
        .iter()
        .filter(|&(_, &penumbra)| penumbra == Penumbra::Middle)
        .map(|(&pixel, _)| value(pixel))
        .collect();
    let between = middle
        .iter()
        .filter(|&&byte| byte > 10 && byte < 245)
        .count();
    assert!(
        middle.len() > 30 && between * 10 > middle.len() * 6,
        "{label}: {between} of {} texels in the penumbra's middle hold neither 0 nor 1",
        middle.len()
    );
    penumbrae
        .keys()
        .filter(|&&pixel| (10..245).contains(&value(pixel)))
        .count()
}

// Plausible defects: a light's size ignored, so its rays all end at its
// centre (a point or spot light's radius, a directional light's angular
// diameter) and its shadow stays hard; the size taken in other units (a
// diameter for a radius, degrees for radians) or drawn about the wrong
// axis, which moves the penumbra's bounds; and the draws not turning from
// frame to frame, which leaves a penumbra's texels 0 or 1, never between.
// The oracle is the geometry: an occluder between the floor and the light,
// and the share of the rays toward the light, drawn over a stratified grid
// as light_surface.wgsl draws them, that each floor texel sees clear, in
// f64. Once converged, the umbra holds 0, the lit floor 1 and the
// penumbra's middle neither.
//
// A denoised slot cannot tell a soft shadow from a hard one at its edge:
// AMD's tile classification softens a hard edge by design
// (ffx_denoiser_shadows_tileclassification.h 380-405, which Wicked runs),
// as the spatial variance about the edge keeps the sample count damped
// and the variance boosted, so its filters blur a few texels each side.
// So the point light is observed in the trace's own hits, before any
// filter, as the share of its frames' rays from each texel that were
// clear, which a hard light keeps exactly 0 or 1 where its edge does not
// cross the texel's block, whose pixels the rays turn over (it is held in slot 4,
// beyond the slot table's first word: decoys outrank it); and the sun,
// through the mask beyond the denoiser's reach of its hard edge, where a
// hard sun leaves 0 or 1 and one with a size leaves its penumbra's middle.
#[test]
fn a_light_with_a_size_softens_its_shadow() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    // Converged frames of a scene with `blocks`, `lights` and `sun`, seen by
    // `camera` over `size`.
    let frames = |blocks: &[Block],
                  lights: &[Light],
                  sun: Option<DirectionalLight>,
                  camera: Camera,
                  size: [u32; 2]| {
        let (mut scene, ids) = scene(gpu, 8., blocks, lights);
        let settings = settings(true);
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let mut input = input(camera, sun);
        input.camera_cut = true;
        let mut hits: Vec<Vec<u8>> = (0..31)
            .map(|_| {
                advance(gpu, &mut renderer, &mut scene, &input, &settings);
                input.camera_cut = false;
                let hits = renderer.traced_shadow_hits().expect("the stage ran");
                test_support::read(&device, &queue, hits.texture(), 16)
            })
            .collect();
        let last = render(gpu, &mut renderer, &mut scene, &input, &settings);
        hits.push(last.hits.clone());
        (last, hits, ids)
    };
    // A point light of radius 0.8 m, over a slab, looked at from the side so
    // that the slab hides only the floor beyond its shadows.
    let size = [256, 256];
    let eye = Vec3::new(0., 9., 9.);
    let camera = camera(eye, Vec3::ZERO, size);
    let slab = Block::new(
        Vec3::new(0., 2.5, 0.),
        Vec3::new(1.6, 0.05, 1.6),
        Mobility::Static,
    );
    let point = |radius: f32| Light {
        position: Vec3::new(0.4, 6., 0.3),
        shape: LightShape::Point { radius },
        intensity: 60.,
        range: 20.,
        casts_shadow: true,
        ..Light::default()
    };
    let decoys = decoys(eye);
    // The last frame, each frame's hits, and the slot that holds the point
    // light, which a light keeps while it is held.
    let point_frames = |radius: f32| {
        let lights: Vec<Light> = decoys.iter().copied().chain([point(radius)]).collect();
        let (last, hits, ids) = frames(&[slab], &lights, None, camera, size);
        let slot = last.slot(ids[decoys.len()].index() as u32);
        assert!(slot >= 4, "the decoys outrank the point light: slot {slot}");
        (last, hits, slot)
    };
    // The share of the frames' rays, whose hits are `frames`, toward slot
    // `slot`'s light from the texel of `pixel` that were clear, as a byte.
    let clear = |frames: &[Vec<u8>], slot: usize, pixel: [u32; 2]| {
        let clear = frames
            .iter()
            .filter(|hits| hit(hits, size, slot, pixel))
            .count();
        (clear * 255).div_ceil(frames.len()) as u8
    };
    let (last, soft, slot) = point_frames(0.8);
    let last = &last;
    let centre = point(0.8).position.as_dvec3();
    let point_penumbrae = penumbrae(last, &camera, &[slab], |position, u, v| {
        let end = centre + disc_point((centre - position).normalize(), u, v) * 0.8;
        let to = end - position;
        (to.normalize(), to.length())
    });
    let soft_between = assert_penumbrae(
        |pixel| clear(&soft, slot, pixel),
        &point_penumbrae,
        "point light",
    );
    let (_, hard, slot) = point_frames(0.);
    let hard_between = point_penumbrae
        .keys()
        .filter(|&&pixel| (10..245).contains(&clear(&hard, slot, pixel)))
        .count();
    assert!(
        hard_between * 4 < soft_between,
        "a point light of size 0 leaves {hard_between} texels between, one of radius 0.8 m {soft_between}"
    );
    // The sun, 30° across, past a wall, looked at from above: the wall's
    // shadow widens away from it, its penumbra's middle reaching beyond the
    // denoiser's reach of the hard shadow's edge.
    let size = [512, 512];
    let height = 9.;
    let looking_at = Vec3::new(1.2, 0., 0.);
    let camera = Camera {
        view: glam::camera::rh::view::look_at_mat4(
            looking_at + Vec3::Y * height,
            looking_at,
            Vec3::NEG_Z,
        ),
        projection: crate::perspective(0.9, 1., 0.1),
        eye: looking_at + Vec3::Y * height,
    };
    let wall = Block::new(
        Vec3::new(0., 1.5, 0.),
        Vec3::new(0.05, 1.5, 3.),
        Mobility::Static,
    );
    let sun = |angular_diameter: f32| DirectionalLight {
        direction: Vec3::new(0.6, -1., 0.),
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter,
        ..DirectionalLight::default()
    };
    let toward = -sun(0.).direction.as_dvec3().normalize();
    let disc = (15f64).to_radians().tan();
    let (soft, _, _) = frames(&[wall], &[], Some(sun(30f32.to_radians())), camera, size);
    let soft = &soft;
    let sun_penumbrae = penumbrae(soft, &camera, &[wall], |_, u, v| {
        (
            (toward + hemisphere_point(toward, u, v) * disc).normalize(),
            f64::from(f32::MAX),
        )
    });
    assert_penumbrae(|pixel| soft.mask(0, pixel), &sun_penumbrae, "the sun");
    let (hard, _, _) = frames(&[wall], &[], Some(sun(0.)), camera, size);
    let hard = &hard;
    // The hard sun's every ray is the one direction: the slab test alone.
    let hard_decisions: std::collections::HashMap<[u32; 2], bool> = floor_texels(hard, &camera)
        .into_iter()
        .filter_map(|(pixel, position)| {
            let occluded = occluded(&[wall], position, toward, (0.01, f64::from(f32::MAX)))?;
            Some((pixel, !occluded))
        })
        .collect();
    let mut beyond = 0;
    let mut between = 0;
    for pixel in interior(&hard_decisions, DENOISER_REACH) {
        let byte = hard.mask(0, pixel);
        let lit = hard_decisions[&pixel];
        assert!(
            if lit { byte > 229 } else { byte < 26 },
            "a hard sun holds {byte} at {pixel:?}, which the oracle lights: {lit}"
        );
        if sun_penumbrae.get(&pixel) == Some(&Penumbra::Middle) {
            beyond += 1;
            between += usize::from((10..245).contains(&soft.mask(0, pixel)));
        }
    }
    assert!(
        beyond > 20 && between * 10 > beyond * 6,
        "{between} of {beyond} texels of the sun's penumbra beyond the denoiser's reach of the hard edge hold neither 0 nor 1"
    );
}

/// The analytic share of a point light of `radius` about `centre` that
/// `blocks` leave clear from `position`: `lit_share` over the points
/// light_surface.wgsl draws on the light's disc facing `position`.
fn point_lit_share(blocks: &[Block], (centre, radius): (DVec3, f64), position: DVec3) -> f64 {
    lit_share(blocks, 0., position, |u, v| {
        let end = centre + disc_point((centre - position).normalize(), u, v) * radius;
        let to = end - position;
        (to.normalize(), to.length())
    })
}

/// The grain of `value` over the tracing texels of `texels` (by their
/// pixel 2q) whose four neighbours (pixels 2 away) are among them too: the
/// mean distance of a texel's value from the mean of its neighbours'.
fn grain(
    texels: &std::collections::HashMap<[u32; 2], f64>,
    value: impl Fn([u32; 2]) -> f64,
) -> f64 {
    let mut sum = 0.;
    let mut count = 0;
    for &[x, y] in texels.keys() {
        let Some(neighbours) = [[2, 0], [-2, 0], [0, 2], [0, -2]]
            .map(|[dx, dy]| [x as i32 + dx, y as i32 + dy])
            .into_iter()
            .map(|[nx, ny]| {
                let pixel = [u32::try_from(nx).ok()?, u32::try_from(ny).ok()?];
                texels.contains_key(&pixel).then(|| value(pixel))
            })
            .collect::<Option<Vec<f64>>>()
        else {
            continue;
        };
        sum += (value([x, y]) - neighbours.iter().sum::<f64>() / 4.).abs();
        count += 1;
    }
    assert!(count > 100, "only {count} texels with four neighbours");
    sum / f64::from(count)
}

// A soft local light, its radius in a game's range (Elemental Dawn's
// shadow-casting lamps are 0.22 to 0.85 m), half hidden from a broad
// stretch of floor by a shade just below it, and casting a wide penumbra
// past a post: most of the floor it lights sees only part of it, so each
// ray's 0 or 1 is noise about a fractional visibility. Plausible defect: a
// slot the denoiser does not filter, whose shadow is then grain where the
// same light in a filtered slot is smooth (the speckling a game showed in
// slot 4). The requirement: a light's shadow does not depend on the slot
// that holds it. Oracles: the same light in a slot the denoiser has always
// filtered (slot 1: no decoys), under the same draws (a hash of the texel
// and the frame, the same for every slot), which the light in slot 4 must
// match at every floor pixel within the rounding the denoiser's one- and
// four-lane programs differ by (`SHAPE_ROUNDING`); and the analytic share
// of the light's sphere each floor texel sees past the blocks
// (`point_lit_share`), against which the slot 4 result's mean error and
// grain (`grain`) may exceed the reference's by no more than that
// rounding: one step for the error, two for the grain, whose stencil
// subtracts two rounded values. The analytic share's own grain, its
// curvature over a texel, is reported beside them.
#[test]
fn a_soft_light_s_shadow_does_not_depend_on_its_slot() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let light = Light {
        position: Vec3::new(0., 3., 0.),
        shape: LightShape::Point { radius: 0.5 },
        intensity: 60.,
        range: 12.,
        casts_shadow: true,
        ..Light::default()
    };
    let blocks = [
        // The shade, 0.15 m below the light's sphere, over the +x half.
        Block::new(
            Vec3::new(0.6, 2.35, 0.),
            Vec3::new(0.6, 0.05, 1.5),
            Mobility::Static,
        ),
        // The post.
        Block::new(
            Vec3::new(-2., 0.6, 0.5),
            Vec3::new(0.25, 0.6, 0.25),
            Mobility::Static,
        ),
    ];
    let size = [128, 128];
    let eye = Vec3::new(0., 9., 4.);
    let camera = camera(eye, Vec3::ZERO, size);
    let settings = settings(true);
    // The converged frame of the light after `decoys`, and its slot.
    let converged = |decoys: &[Light]| {
        let lights: Vec<Light> = decoys.iter().copied().chain([light]).collect();
        let (mut scene, ids) = scene(gpu, 8., &blocks, &lights);
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let mut input = input(camera, None);
        input.camera_cut = true;
        for _ in 0..15 {
            advance(gpu, &mut renderer, &mut scene, &input, &settings);
            input.camera_cut = false;
        }
        let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
        let slot = observed.slot(ids[decoys.len()].index() as u32);
        (observed, slot)
    };
    let (reference, reference_slot) = converged(&[]);
    let (watched, slot) = converged(&decoys(eye));
    assert_eq!(reference_slot, 1, "the reference's light holds slot 1");
    assert!(
        slot >= 4,
        "the decoys outrank the watched light: slot {slot}"
    );
    // The penumbra: the floor texels that see between 5% and 95% of the
    // light.
    let sphere = (light.position.as_dvec3(), 0.5);
    let analytic: std::collections::HashMap<[u32; 2], f64> = floor_texels(&reference, &camera)
        .into_iter()
        .map(|(pixel, position)| (pixel, point_lit_share(&blocks, sphere, position)))
        .filter(|&(_, share)| share > 0.05 && share < 0.95)
        .collect();
    assert!(
        analytic.len() > 300,
        "only {} penumbra texels",
        analytic.len()
    );
    fn visibility(observed: &Observed, slot: usize) -> impl Fn([u32; 2]) -> f64 + '_ {
        move |pixel| f64::from(observed.mask(slot, pixel)) / 255.
    }
    let error = |observed: &Observed, slot: usize| {
        analytic
            .iter()
            .map(|(&pixel, &share)| (visibility(observed, slot)(pixel) - share).abs())
            .sum::<f64>()
            / analytic.len() as f64
    };
    let step = f64::from(SHAPE_ROUNDING) / 255.;
    let [reference_error, watched_error] = [(&reference, reference_slot), (&watched, slot)]
        .map(|(observed, slot)| error(observed, slot));
    let [reference_grain, watched_grain] = [(&reference, reference_slot), (&watched, slot)]
        .map(|(observed, slot)| grain(&analytic, visibility(observed, slot)));
    let analytic_grain = grain(&analytic, |pixel| analytic[&pixel]);
    // Every floor pixel, at full resolution.
    let [width, height] = size;
    let mut apart = 0;
    let mut floor = 0;
    for y in 0..height {
        for x in 0..width {
            if reference
                .position(&camera, [x, y])
                .is_none_or(|position| position.y.abs() > 1e-3)
            {
                continue;
            }
            floor += 1;
            apart = apart.max(
                reference
                    .mask(reference_slot, [x, y])
                    .abs_diff(watched.mask(slot, [x, y])),
            );
        }
    }
    let measured = format!(
        "{} penumbra texels, {floor} floor pixels: slot {slot} is up to {apart} steps from slot {reference_slot}; mean error against the analytic share {watched_error:.4} in slot {slot}, {reference_error:.4} in slot {reference_slot}; grain {watched_grain:.4} in slot {slot}, {reference_grain:.4} in slot {reference_slot}, {analytic_grain:.4} analytic",
        analytic.len()
    );
    assert!(apart <= SHAPE_ROUNDING, "{measured}");
    assert!(watched_error <= reference_error + step, "{measured}");
    assert!(watched_grain <= reference_grain + 2. * step, "{measured}");
}

// `FrameInput::shadow_softness` scales a local light's size for its
// ray-traced shadow, as it scales the directional light's disc and the
// maps' penumbrae. Plausible defects: the scale ignored by the trace's
// local lights, so their penumbra keeps the light's own radius; or applied
// twice, or to the range or position instead. The oracle is the geometry:
// the share of the rays toward a sphere of the light's radius times the
// scale (`lit_share`), drawn as light_surface.wgsl draws them, that each
// floor texel sees past a slab, against the share of the frames' rays the
// trace found clear there (its own hits, before any filter): at a scale of
// 2 the wider penumbra's umbra holds 0, its lit floor 1 and its middle
// neither; at 0 the light is a point, whose shadow is hard, 0 or 1 at
// every texel whose block's four pixels the oracle decides alike, the
// trace's rays leaving each of them in turn (S-37).
#[test]
fn a_local_light_s_traced_penumbra_follows_the_shadow_softness() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [192, 192];
    let camera = camera(Vec3::new(0., 9., 9.), Vec3::ZERO, size);
    let slab = Block::new(
        Vec3::new(0., 2.5, 0.),
        Vec3::new(1.6, 0.05, 1.6),
        Mobility::Static,
    );
    let radius = 0.4;
    let light = Light {
        position: Vec3::new(0.4, 6., 0.3),
        shape: LightShape::Point { radius },
        intensity: 60.,
        range: 20.,
        casts_shadow: true,
        ..Light::default()
    };
    let centre = light.position.as_dvec3();
    let settings = settings(true);
    for softness in [2., 0.] {
        let (mut scene, ids) = scene(gpu, 8., &[slab], &[light]);
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let mut input = input(camera, None);
        input.shadow_softness = softness;
        input.camera_cut = true;
        let first = render(gpu, &mut renderer, &mut scene, &input, &settings);
        let slot = first.slot(ids[0].index() as u32);
        input.camera_cut = false;
        // Each frame's hits: the first's and those of 23 more.
        let hits: Vec<Vec<u8>> = std::iter::once(first.hits.clone())
            .chain((0..23).map(|_| {
                advance(gpu, &mut renderer, &mut scene, &input, &settings);
                let hits = renderer.traced_shadow_hits().expect("the stage ran");
                test_support::read(&device, &queue, hits.texture(), 16)
            }))
            .collect();
        let clear = |pixel: [u32; 2]| {
            let clear = hits
                .iter()
                .filter(|hits| hit(hits, first.size, slot, pixel))
                .count();
            (clear * 255).div_ceil(hits.len()) as u8
        };
        let scaled = f64::from(radius * softness);
        let oracle = penumbrae(&first, &camera, &[slab], |position, u, v| {
            let end = centre + disc_point((centre - position).normalize(), u, v) * scaled;
            let to = end - position;
            (to.normalize(), to.length())
        });
        let label = format!("shadow softness {softness}");
        if softness > 0. {
            assert_penumbrae(clear, &oracle, &label);
        } else {
            let ray = |position: DVec3, _, _| {
                let to = centre - position;
                (to.normalize(), to.length())
            };
            let decided: Vec<_> = floor_texels(&first, &camera)
                .into_iter()
                .filter_map(|(pixel, _)| {
                    let [one, rest @ ..] = block_floor(&first, &camera, pixel)?
                        .map(|position| penumbra(&[slab], position, ray));
                    (one != Some(Penumbra::Middle) && rest.iter().all(|other| *other == one))
                        .then_some((pixel, one?))
                })
                .collect();
            assert!(decided.len() > 1000, "{label}: {} texels", decided.len());
            for (pixel, penumbra) in decided {
                let byte = clear(pixel);
                assert_eq!(
                    byte,
                    if penumbra == Penumbra::Lit { 255 } else { 0 },
                    "{label}: {pixel:?} is {penumbra:?}"
                );
            }
        }
    }
}

// A rectangle light lying on its fixture's face, as a game's ceiling bar
// carries one (#228): the light's rays end at points drawn on that face,
// so a ray that ends exactly there, its interval closed, meets the
// fixture at its end, and rounding decides whether it calls the light
// occluded. Plausible defect: the visibility ray ending at the point it
// draws on the light rather than short of it. The oracle is the geometry:
// the fixture lies wholly at and above the light's plane, and nothing
// else stands between the floor and the light, so every floor texel the
// light reaches sees it. The fixture is double-sided, so the shadow side
// policy takes its face from either side, and its bounds are exact in
// binary, so the face lies in the light's plane exactly. Before the fix
// 2,327 of 8,767 floor texels read shadowed (Metal's candidate form). The
// trace's own hits are observed, before any filter.
#[test]
fn a_rectangle_lights_own_fixture_does_not_shadow_it() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let rectangle = Light {
        position: Vec3::new(0., 3., 0.),
        shape: LightShape::Rect {
            direction: Vec3::NEG_Y,
            width_axis: Vec3::X,
            width: 4.,
            height: 0.25,
        },
        intensity: 20.,
        range: 12.,
        casts_shadow: true,
        ..Light::default()
    };
    let eye = Vec3::new(0., 8., 7.);
    let decoys = decoys(eye);
    let lights: Vec<Light> = decoys.iter().copied().chain([rectangle]).collect();
    let (mut scene, ids) = scene(gpu, 6., &[], &lights);
    // The fixture: a black slab 4 m by 0.25 m and 0.25 m thick, its
    // underside the light's face.
    let mut fixture = test_support::cube();
    fixture.materials[0].base = [0., 0., 0., 1.];
    fixture.materials[0].double_sided = true;
    let model = scene.add_asset(&device, &queue, fixture).unwrap().model;
    let state = InstanceState {
        pose: Mat4::from_scale_rotation_translation(
            Vec3::new(4., 0.25, 0.25),
            Quat::IDENTITY,
            Vec3::new(0., 3.125, 0.),
        ),
        ..InstanceState::new(model)
    };
    scene
        .add_instance(&device, &queue, state, Mobility::Static)
        .unwrap();
    let size = [256, 192];
    let camera = camera(eye, Vec3::ZERO, size);
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera, None);
    input.camera_cut = true;
    let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
    let slot = observed.slot(ids[decoys.len()].index() as u32);
    assert!(slot >= 4, "the decoys outrank the rectangle: slot {slot}");
    let texels = floor_texels(&observed, &camera);
    let reached: Vec<_> = texels
        .iter()
        .filter(|(_, position)| {
            position.distance(rectangle.position.as_dvec3()) < f64::from(rectangle.range) - 1e-3
        })
        .collect();
    let shadowed: Vec<_> = reached
        .iter()
        .filter(|(pixel, _)| !observed.hit(slot, *pixel))
        .map(|(pixel, _)| *pixel)
        .collect();
    assert!(
        reached.len() > 1000,
        "{} floor texels reached",
        reached.len()
    );
    assert!(
        shadowed.is_empty(),
        "{} of {} floor texels hold the rectangle shadowed by its own fixture, such as {:?}",
        shadowed.len(),
        reached.len(),
        &shadowed[..shadowed.len().min(4)]
    );
}

/// The tracing texels of `observed` on the top of `block` (its height, and
/// within its extent less 2 cm), each with the world position its depth
/// gives, as `floor_texels` takes the floor's.
fn top_texels(observed: &Observed, camera: &Camera, block: Block) -> Vec<([u32; 2], DVec3)> {
    let [width, height] = observed.size;
    let top = f64::from(block.centre.y + block.half.y);
    let (centre, half) = (block.centre.as_dvec3(), block.half.as_dvec3());
    (0..height)
        .step_by(2)
        .flat_map(|y| (0..width).step_by(2).map(move |x| [x, y]))
        .filter_map(|pixel| {
            let position = observed.position(camera, pixel)?;
            ((position.y - top).abs() < 1e-3
                && (position.x - centre.x).abs() < half.x - 0.02
                && (position.z - centre.z).abs() < half.z - 0.02)
                .then_some((pixel, position))
        })
        .collect()
}

/// Asserts that the trace's hits of `slot` in `observed` hold, at each of
/// `texels` the oracle decides, `light`'s visibility past `blocks`: clear
/// where unoccluded, dark where occluded or out of range. Returns how
/// many texels the light reaches unoccluded and occluded.
fn assert_slot(
    observed: &Observed,
    slot: usize,
    texels: &[([u32; 2], DVec3)],
    (light, blocks): (&Light, &[Block]),
    label: &str,
) -> [usize; 2] {
    let mut decided = [0; 2];
    for &(pixel, position) in texels {
        let Some(visible) = local_visibility(light, position, blocks) else {
            continue;
        };
        let expected = match visible {
            None => false,
            Some(visible) => {
                decided[usize::from(!visible)] += 1;
                visible
            }
        };
        assert_eq!(
            observed.hit(slot, pixel),
            expected,
            "{label}: slot {slot} at {pixel:?} ({position:?}): the oracle says {visible:?}"
        );
    }
    decided
}

// Test the same point light on moving and static surfaces, with both
// watched lights beyond the first word of the slot table. Compare the
// trace's hits with ray-box intersections from each texel in f64.
#[test]
fn later_slots_trace_point_lights_on_static_and_moving_receivers() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let moving = Block::new(
        Vec3::new(1.5, 1., 0.),
        Vec3::new(1.2, 0.25, 1.2),
        Mobility::Moving,
    );
    let slab = Block::new(
        Vec3::new(0.5, 2.5, 0.),
        Vec3::new(1., 0.1, 1.),
        Mobility::Static,
    );
    let shade = Block::new(
        Vec3::new(0., 4., 0.),
        Vec3::new(0.4, 0.05, 0.4),
        Mobility::Static,
    );
    let blocks = [moving, slab, shade];
    let above = Light {
        position: Vec3::new(0., 6., 0.),
        shape: LightShape::Point { radius: 0. },
        intensity: 40.,
        range: 8.,
        casts_shadow: true,
        ..Light::default()
    };
    let side = Light {
        position: Vec3::new(-3., 5., 2.),
        shape: LightShape::Point { radius: 0. },
        intensity: 40.,
        range: 9.,
        casts_shadow: true,
        ..Light::default()
    };
    let eye = Vec3::new(0., 10., 8.);
    let [one, two, three] = decoys(eye);
    let decoys = [one, two, three, one];
    let lights: Vec<_> = decoys.iter().copied().chain([above, side]).collect();
    let (mut scene, ids) = scene(gpu, 6., &blocks, &lights);
    let size = [256, 192];
    let camera = camera(eye, Vec3::new(0., 0., -0.5), size);
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut input = input(camera, None);
    input.camera_cut = true;
    // Transmission requests maps even though the floor takes the mask.
    // Give the four higher-ranked lights all the space in a small atlas.
    // The watched lights must still cast the same shadows and illuminate
    // the same open receivers as with room for all six.
    let mut leaf = quad(1., true);
    leaf.materials[0].diffuse_transmission = 1.;
    scene.add_asset(&device, &queue, leaf).unwrap();
    let reference = render(gpu, &mut renderer, &mut scene, &input, &settings);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    renderer
        .view
        .shadows
        .local
        .test_allocation()
        .limit_to_four_cubes();
    let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
    assert_eq!(renderer.view.local_shadow_stats().unshadowed, 2);
    assert!(reference.red.iter().any(|&r| r > 0.05));
    assert!(
        observed.red == reference.red,
        "atlas overflow changed opaque lighting"
    );
    let [above_slot, side_slot] =
        [0, 1].map(|i| observed.slot(ids[decoys.len() + i].index() as u32));
    assert!(
        above_slot >= 4 && side_slot >= 4,
        "the decoys outrank the watched lights: {above_slot}, {side_slot}"
    );
    let floor = floor_texels(&observed, &camera);
    let unreached = floor
        .iter()
        .filter(|(_, position)| local_visibility(&above, *position, &blocks) == Some(None))
        .count();
    assert!(
        unreached > 20,
        "{unreached} floor texels beyond the overhead light's range"
    );
    let checks = [
        ("floor overhead", above_slot, &floor, &above),
        ("floor from the side", side_slot, &floor, &side),
        (
            "moving block",
            above_slot,
            &top_texels(&observed, &camera, moving),
            &above,
        ),
        (
            "static slab",
            above_slot,
            &top_texels(&observed, &camera, slab),
            &above,
        ),
    ];
    for (what, slot, texels, light) in checks {
        let [lit, shadowed] = assert_slot(&observed, slot, texels, (light, &blocks), what);
        assert!(
            lit > 10 && shadowed > 10,
            "{what}: only {lit} lit and {shadowed} shadowed texels decided of {}",
            texels.len()
        );
    }
}

/// A box of `test_support::cube` at `block`, its material as `material`
/// leaves it.
fn add_box(
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    scene: &mut Scene,
    block: Block,
    material: impl FnOnce(&mut crate::asset::Material),
) {
    let mut asset = test_support::cube();
    material(&mut asset.materials[0]);
    let model = scene.add_asset(device, queue, asset).unwrap().model;
    let state = InstanceState {
        pose: Mat4::from_scale_rotation_translation(block.half * 2., Quat::IDENTITY, block.centre),
        ..InstanceState::new(model)
    };
    scene
        .add_instance(device, queue, state, block.mobility)
        .unwrap();
}

/// The thin-feature scene's output size, camera position and the distance
/// from it to the receivers' front faces, at z = 0, facing the camera.
const THIN_SIZE: [u32; 2] = [64, 64];
const THIN_EYE: Vec3 = Vec3::new(0., 1., 5.);
const THIN_DEPTH: f32 = 5.;

/// A receiver of the thin-feature scene: a box whose front face, at z = 0,
/// covers the centres of render pixels `columns` by `rows` (inclusive) and
/// no other's, 1 cm deep.
fn thin_receiver(camera: &Camera, columns: [u32; 2], rows: [u32; 2]) -> Block {
    let [width, height] = THIN_SIZE.map(|side| side as f32);
    let x = |column: u32| {
        ((column as f32 + 0.5) / width * 2. - 1.) / camera.projection.x_axis.x * THIN_DEPTH
    };
    let y = |row: u32| {
        THIN_EYE.y
            + (1. - (row as f32 + 0.5) / height * 2.) / camera.projection.y_axis.y * THIN_DEPTH
    };
    // 0.3 of a pixel beyond the outer pixels' centres, short of the next's.
    let margin = 0.3 * 2. * THIN_DEPTH / (camera.projection.x_axis.x * width);
    let [left, right] = columns.map(x);
    let [top, bottom] = rows.map(y);
    Block::new(
        Vec3::new((left + right) / 2., (top + bottom) / 2., -0.005),
        Vec3::new(
            (right - left) / 2. + margin,
            (top - bottom) / 2. + margin,
            0.005,
        ),
        Mobility::Static,
    )
}

/// Whether `position` lies on `block`'s front face (z = 0).
fn on_front(block: Block, position: DVec3) -> bool {
    let (centre, half) = (block.centre.as_dvec3(), block.half.as_dvec3());
    (position.z - (centre.z + half.z)).abs() < 1e-3
        && (position.x - centre.x).abs() <= half.x + 1e-3
        && (position.y - centre.y).abs() <= half.y + 1e-3
}

// Thin lit features one render pixel across, against the sky and in front
// of an unlit surface, beside a broad panel the sun's shadow covers. The
// trace takes one ray per 2×2 block, so a bar at an odd column (or row)
// lies where no even pixel samples it: its blocks' even pixels are the
// sky or the unlit surface, which hold no receiver. Plausible defects: the
// upsample weighing those texels' zeros, so an unoccluded bar reads as
// shadowed (#771); and a fix that turns a real shadow to 1 where it meets
// the sky (the panel's edge pixels, whose taps are a shadowed texel and a
// sky texel), or that the denoiser's history then moves. The oracle
// is the boxes' geometry in f64, the slab test from each receiver pixel's
// position toward the sun past the other boxes: nothing occludes the bars,
// and the slab above the panel occludes all of it. Each scene runs a
// camera cut and then still frames, whose denoiser and temporal histories
// accumulate.
#[test]
fn thin_lit_features_against_the_sky_are_unoccluded() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let camera = camera(THIN_EYE, THIN_EYE - Vec3::Z * THIN_DEPTH, THIN_SIZE);
    let odd_column = thin_receiver(&camera, [33, 33], [8, 48]);
    let odd_row = thin_receiver(&camera, [28, 60], [55, 55]);
    let panel = thin_receiver(&camera, [4, 13], [8, 48]);
    let to_sun = Vec3::new(0., 1., 0.6).normalize();
    // Across every ray from the panel's front face toward the sun, above
    // the view.
    let rise = 4.;
    let slab = Block::new(
        Vec3::new(
            panel.centre.x,
            panel.centre.y + rise,
            rise * to_sun.z / to_sun.y,
        ),
        Vec3::new(
            panel.half.x + 0.3,
            0.05,
            panel.half.y * to_sun.z / to_sun.y + 0.3,
        ),
        Mobility::Static,
    );
    let receivers = [odd_column, odd_row, panel];
    let sun = DirectionalLight {
        direction: -to_sun,
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    let settings = settings(true);
    for unlit_behind in [false, true] {
        let mut scene = Scene::new(&device, &queue);
        for block in receivers.into_iter().chain([slab]) {
            add_box(gpu, &mut scene, block, |_| ());
        }
        if unlit_behind {
            let wall = Block::new(
                Vec3::new(0., 1., -3.),
                Vec3::new(20., 20., 0.05),
                Mobility::Static,
            );
            add_box(gpu, &mut scene, wall, |material| material.unlit = true);
        }
        let mut renderer = TestRenderer::for_test(&device, &queue, THIN_SIZE, &settings);
        let mut input = input(camera, Some(sun));
        for frame in 0..8 {
            input.camera_cut = frame == 0;
            let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
            assert!(renderer.ray_traced_shadows_in_effect(&settings, &settings, &scene));
            let label = format!(
                "frame {frame}, {}",
                if unlit_behind {
                    "an unlit wall behind"
                } else {
                    "the sky behind"
                }
            );
            let receiver = |pixel: [u32; 2]| {
                let position = observed.position(&camera, pixel)?;
                receivers
                    .iter()
                    .position(|&block| on_front(block, position))
                    .map(|index| (index, position))
            };
            // The premise: the odd bars' pixels have no receiver either side
            // across them.
            let mut lone = [0; 2];
            let mut decided = [0; 2];
            for y in 1..THIN_SIZE[1] - 1 {
                for x in 1..THIN_SIZE[0] - 1 {
                    let Some((index, position)) = receiver([x, y]) else {
                        continue;
                    };
                    // A lone bar pixel must lie on an odd column or row,
                    // where no even pixel samples the bar.
                    if index == 0
                        && receiver([x - 1, y]).is_none()
                        && receiver([x + 1, y]).is_none()
                    {
                        assert_eq!(x % 2, 1, "{label}: the bar across x is at column {x}");
                        lone[0] += 1;
                    }
                    if index == 1
                        && receiver([x, y - 1]).is_none()
                        && receiver([x, y + 1]).is_none()
                    {
                        assert_eq!(y % 2, 1, "{label}: the bar across y is at row {y}");
                        lone[1] += 1;
                    }
                    let others: Vec<Block> = receivers
                        .iter()
                        .enumerate()
                        .filter(|&(other, _)| other != index)
                        .map(|(_, &block)| block)
                        .chain([slab])
                        .collect();
                    let Some(occluded) = occluded(
                        &others,
                        position,
                        to_sun.as_dvec3(),
                        (0.01, f64::from(f32::MAX)),
                    ) else {
                        continue;
                    };
                    // The panel holds the oracle's 0 or 1. The bars hold
                    // the oracle's side of half: they trace rays of their
                    // own (#794), which the sun's denoiser filters, and it
                    // leaves a bar's end a step short of 1, where the
                    // defect read them as shadowed.
                    let byte = observed.mask(0, [x, y]);
                    if index == 2 {
                        assert_eq!(
                            byte,
                            if occluded { 0 } else { 255 },
                            "{label}: the panel at {x}, {y} ({position:?}): the oracle says occluded {occluded}"
                        );
                    } else {
                        assert_eq!(
                            byte < 128,
                            occluded,
                            "{label}: bar {index} at {x}, {y} ({position:?}) holds {byte}: the oracle says occluded {occluded}"
                        );
                    }
                    decided[usize::from(occluded)] += 1;
                }
            }
            assert!(
                lone.iter().all(|&count| count > 20),
                "{label}: only {lone:?} lone bar pixels"
            );
            let [lit, shadowed] = decided;
            assert!(
                lit > 60 && shadowed > 200,
                "{label}: only {lit} lit and {shadowed} shadowed receiver pixels decided"
            );
        }
    }
}

/// The width in render pixels of the bars either side of the thin-feature
/// test's slits: two, so the upsample's search, one tracing texel either
/// side of a slit's block, reaches the far surface beside them.
const SLIT_BARS: u32 = 2;

// Bars one render pixel wide at an odd column and at an odd row, lit and
// shadowed, against the sky, in front of a lit wall and in front of a
// shadowed one; and slits one pixel wide, at an odd column and an odd row,
// between bars two pixels wide, showing a wall of the opposite state to
// theirs. A hard local light in slot 4, beyond the slot table's first
// word, shines on them. No even pixel samples such a bar or slit. Plausible defects: a texel that always stands for its
// even pixel, so no ray leaves the bar, which then reads lit against the
// sky (no tap holds a receiver) and takes the wall's visibility in front
// of one, at the upsample's least weight (#794); a choice that gives an
// edge's blocks to the bar beyond the pixels the even grid misses, or a
// search that weighs the bar, so that the wall beside it, at even pixels
// or odd, takes the bar's visibility; the record of the pixel a texel
// stands for misread, so the bar's texel is weighed at another depth; and
// a slit that takes its bars' visibility, which its four taps, both bars,
// give at the least weight, where the search finds the wall about it. The
// oracle is the boxes' geometry in f64: the slab test from each receiver
// pixel's position toward the light past the other boxes, whose side of
// half each pixel holds, as the sun's thin features do
// (`thin_lit_features_against_the_sky_are_unoccluded`): the denoiser
// filters every slot, and it weighs the bar's texel and the wall's beside
// it by their depths' similarity, which it does not take to zero, so a
// value moves from the oracle's 0 or 1 but each defect above puts it on
// the other side. A slab out of view above each shadowed bar crosses all
// of its rays and none of the others'; for the shadowed wall, a canopy out
// of view crosses the wall's rays and none of the bars'. A camera cut and
// then still frames, whose histories hold the same values.
#[test]
fn thin_features_take_their_own_shadow_and_leave_the_surface_behind_its() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let camera = camera(THIN_EYE, THIN_EYE - Vec3::Z * THIN_DEPTH, THIN_SIZE);
    let light = Light {
        position: Vec3::new(0., 30., 3.),
        shape: LightShape::Point { radius: 0. },
        intensity: 4000.,
        range: 40.,
        casts_shadow: true,
        ..Light::default()
    };
    // Lit and shadowed, across x at odd columns and across y at odd rows.
    let single = [
        (false, thin_receiver(&camera, [33, 33], [8, 28])),
        (true, thin_receiver(&camera, [43, 43], [8, 28])),
        (false, thin_receiver(&camera, [10, 30], [37, 37])),
        (true, thin_receiver(&camera, [10, 30], [55, 55])),
    ];
    // The slits: column 33 over rows 8 to 28, and row 37 over columns 10 to
    // 30, each between two bars, all of state `shadowed`.
    let slit = |[x, y]: [u32; 2]| {
        (x == 33 && (8..=28).contains(&y)) || (y == 37 && (10..=30).contains(&x))
    };
    let slit_bars = |shadowed: bool| {
        [
            thin_receiver(&camera, [33 - SLIT_BARS, 32], [8, 28]),
            thin_receiver(&camera, [34, 33 + SLIT_BARS], [8, 28]),
            thin_receiver(&camera, [10, 30], [37 - SLIT_BARS, 36]),
            thin_receiver(&camera, [10, 30], [38, 37 + SLIT_BARS]),
        ]
        .map(|bar| (shadowed, bar))
    };
    // The box 5 m above `bar` that every ray from its front face toward the
    // light crosses, 3 cm about the points they cross its height at.
    let shade = |bar: Block| {
        let height = bar.centre.y + bar.half.y + 5.;
        let crossings = [(-1., -1.), (1., -1.), (-1., 1.), (1., 1.)].map(|(sx, sy)| {
            let corner = bar.centre + bar.half * Vec3::new(sx, sy, 1.);
            corner
                + (light.position - corner) * ((height - corner.y) / (light.position.y - corner.y))
        });
        let low = crossings.iter().copied().reduce(Vec3::min).unwrap();
        let high = crossings.iter().copied().reduce(Vec3::max).unwrap();
        Block::new(
            Vec3::new((low.x + high.x) / 2., height, (low.z + high.z) / 2.),
            Vec3::new(
                (high.x - low.x) / 2. + 0.03,
                0.02,
                (high.z - low.z) / 2. + 0.03,
            ),
            Mobility::Static,
        )
    };
    let wall = Block::new(
        Vec3::new(0., 1., -3.),
        Vec3::new(20., 20., 0.05),
        Mobility::Static,
    );
    let canopy = Block::new(
        Vec3::new(0., 6., -2.),
        Vec3::new(5., 0.05, 0.7),
        Mobility::Static,
    );
    // Each scene: its label, its bars, whether a wall lies behind them and
    // whether the canopy shadows it, and whether it shows slits.
    let scenes = [
        ("bars against the sky", single, false, false, false),
        ("bars before a lit wall", single, true, false, false),
        ("bars before a shadowed wall", single, true, true, false),
        ("slits onto a lit wall", slit_bars(true), true, false, true),
        (
            "slits onto a shadowed wall",
            slit_bars(false),
            true,
            true,
            true,
        ),
    ];
    let settings = settings(true);
    for (scene_label, bars, behind, shadowed_wall, slits) in scenes {
        let mut blocks: Vec<Block> = bars.iter().map(|&(_, bar)| bar).collect();
        blocks.extend(
            bars.iter()
                .filter(|(shadowed, _)| *shadowed)
                .map(|&(_, bar)| shade(bar)),
        );
        if behind {
            blocks.push(wall);
        }
        if shadowed_wall {
            blocks.push(canopy);
        }
        let mut scene = Scene::new(&device, &queue);
        for &block in &blocks {
            add_box(gpu, &mut scene, block, |_| ());
        }
        for decoy in decoys(THIN_EYE) {
            scene.add_light(&device, &queue, decoy).unwrap();
        }
        let key = scene.add_light(&device, &queue, light).unwrap().index() as u32;
        let mut renderer = TestRenderer::for_test(&device, &queue, THIN_SIZE, &settings);
        let mut input = input(camera, None);
        for frame in 0..4 {
            input.camera_cut = frame == 0;
            let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
            let slot = observed.slot(key);
            assert!(slot >= 4, "the decoys outrank the light: slot {slot}");
            let label = format!("frame {frame}, {scene_label}");
            // Which receiver a pixel shows: a bar by its index, or the wall.
            let receiver = |[x, y]: [u32; 2]| {
                if x >= THIN_SIZE[0] || y >= THIN_SIZE[1] {
                    return None;
                }
                let position = observed.position(&camera, [x, y])?;
                let index = bars
                    .iter()
                    .position(|&(_, bar)| on_front(bar, position))
                    .or_else(|| (behind && on_front(wall, position)).then_some(bars.len()))?;
                Some((index, position))
            };
            // Decided pixels: each bar's; the wall's within two pixels
            // across a single bar, at even and at odd pixels across it; and
            // the slits'.
            let mut bar_pixels = [0; 4];
            let mut beside = [[0; 2]; 4];
            let mut slit_pixels = 0;
            for y in 0..THIN_SIZE[1] {
                for x in 0..THIN_SIZE[0] {
                    let Some((index, position)) = receiver([x, y]) else {
                        continue;
                    };
                    let receiving = bars.get(index).map_or(wall, |&(_, bar)| bar);
                    let others: Vec<Block> = blocks
                        .iter()
                        .copied()
                        .filter(|block| {
                            (block.centre, block.half) != (receiving.centre, receiving.half)
                        })
                        .collect();
                    let to_light = light.position.as_dvec3() - position;
                    let distance = to_light.length();
                    let Some(occluded) =
                        occluded(&others, position, to_light / distance, (0.01, distance))
                    else {
                        continue;
                    };
                    let byte = observed.mask(slot, [x, y]);
                    assert_eq!(
                        byte < 128,
                        occluded,
                        "{label}: receiver {index} at {x}, {y} ({position:?}) holds {byte}: the oracle says occluded {occluded}"
                    );
                    if index < bars.len() {
                        assert_eq!(
                            occluded, bars[index].0,
                            "{label}: bar {index}'s premise at {x}, {y}"
                        );
                        bar_pixels[index] += 1;
                        continue;
                    }
                    if slits {
                        if slit([x, y]) {
                            assert_eq!(
                                occluded, shadowed_wall,
                                "{label}: the slit's premise at {x}, {y}"
                            );
                            slit_pixels += 1;
                        }
                        continue;
                    }
                    for (bar, &(_, block)) in bars.iter().enumerate() {
                        let across_x = block.half.x < block.half.y;
                        for step in [-2, -1, 1, 2] {
                            let [nx, ny] = if across_x {
                                [x as i32 + step, y as i32]
                            } else {
                                [x as i32, y as i32 + step]
                            };
                            if nx >= 0
                                && ny >= 0
                                && receiver([nx as u32, ny as u32])
                                    .is_some_and(|(near, _)| near == bar)
                            {
                                beside[bar][((if across_x { x } else { y }) % 2) as usize] += 1;
                                break;
                            }
                        }
                    }
                }
            }
            assert!(
                bar_pixels.iter().all(|&count| count >= 15),
                "{label}: only {bar_pixels:?} bar pixels decided"
            );
            if slits {
                assert!(
                    slit_pixels >= 30,
                    "{label}: only {slit_pixels} slit pixels decided"
                );
            } else if behind {
                assert!(
                    beside.iter().flatten().all(|&count| count >= 15),
                    "{label}: only {beside:?} wall pixels beside the bars, even and odd, decided"
                );
            }
        }
    }
}

/// The normal-mapped plane's height: the distance from the render origin
/// at which a position's rounding is about 8 µm a unit in the last place.
const TILTED_HEIGHT: f32 = 100.;

/// A plane facing +Y at `TILTED_HEIGHT`, 30 m to each side, its U along -X
/// and V along +Z; its normal map tilts the base normal 37° toward +U (X
/// 0.6, Z 0.8), and where `coat`, a clearcoat whose normal map tilts the
/// coat's 37° toward -U.
fn tilted_plane(coat: bool) -> Asset {
    let half = 30.;
    let mut asset = test_support::cube();
    asset.meshes = vec![CpuMesh {
        vertices: [(-1., -1.), (1., -1.), (1., 1.), (-1., 1.)]
            .map(|(x, z)| Vertex {
                uv1: [0.0; 2],
                tangent: [0.; 4],
                position: [x * half, TILTED_HEIGHT, z * half],
                normal: [0., 1., 0.],
                uv: [(1. - x) / 2., (z + 1.) / 2.],
                color: [1.; 4],
            })
            .to_vec(),
        indices: vec![0, 2, 1, 0, 3, 2],
        material: 0,
        deformation: Default::default(),
    }];
    let material = &mut asset.materials[0];
    material.double_sided = false;
    material.normal_texture = Some(crate::asset::MaterialTexture::new(0));
    if coat {
        material.clearcoat = 1.;
        material.coat_roughness = 0.1;
        material.coat_normal_texture = Some(crate::asset::MaterialTexture::new(1));
    }
    asset.images = [204, 51]
        .map(|x| {
            crate::asset::Image::Rgba8(image::RgbaImage::from_pixel(
                4,
                4,
                image::Rgba([x, 128, 230, 255]),
            ))
        })
        .to_vec();
    asset
}

// A normal-mapped plane 100 m from the render origin under a sun 15° above
// it, whose map tilts the base normal away from the sun while the geometry
// (and, with a clearcoat, the coat's mapped normal) faces it. Plausible
// defect: the shadow ray's origin lifted along the base normal flipped to
// the ray's side, which points into the surface here, by more than the ray
// rises before its TMin, so the ray meets its own plane from behind
// (#771). The oracle: nothing but the plane is in the scene, and the sun
// reaches it (its geometry normal faces the sun), so every pixel on it is
// unoccluded.
#[test]
fn a_normal_mapped_surface_does_not_shadow_itself() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let elevation = 15_f32.to_radians();
    let to_sun = Vec3::new(elevation.cos(), elevation.sin(), 0.);
    let sun = DirectionalLight {
        direction: -to_sun,
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..DirectionalLight::default()
    };
    // The maps' normals as the fixture authors them: the base's, about
    // (-0.6, 0.8, 0), faces away from the sun, and the coat's, about
    // (0.6, 0.8, 0), toward it, as the geometry's +Y does.
    let size = [64, 64];
    let eye = Vec3::new(0., TILTED_HEIGHT + 4., 4.);
    let camera = camera(eye, Vec3::new(0., TILTED_HEIGHT, 0.), size);
    let settings = settings(true);
    for coated in [false, true] {
        let mut scene = Scene::new(&device, &queue);
        test_support::add_static(&device, &queue, &mut scene, tilted_plane(coated));
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let mut input = input(camera, Some(sun));
        for frame in 0..4 {
            input.camera_cut = frame == 0;
            let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
            assert!(renderer.ray_traced_shadows_in_effect(&settings, &settings, &scene));
            let mut shadowed = Vec::new();
            let mut on_plane = 0;
            for y in 0..size[1] {
                for x in 0..size[0] {
                    let Some(position) = observed.position(&camera, [x, y]) else {
                        continue;
                    };
                    if (position.y - f64::from(TILTED_HEIGHT)).abs() > 1e-2 {
                        continue;
                    }
                    on_plane += 1;
                    if observed.mask(0, [x, y]) != 255 {
                        shadowed.push([x, y]);
                    }
                }
            }
            assert_eq!(on_plane, size[0] * size[1], "the plane fills the view");
            assert!(
                shadowed.is_empty(),
                "frame {frame}, coated {coated}: {} of {on_plane} pixels shadowed, as {:?}",
                shadowed.len(),
                &shadowed[..shadowed.len().min(8)]
            );
        }
    }
}

mod casters;
mod edges;
mod history;
mod resources;

// Plausible defects (B-4 and B-27 of the 2026-11-18 history audit, S-25):
// a frame rendered and not finished, its encoder dropped or its commands
// submitted, restarts the shadow mask's history, advances the slots' seed
// or their assignment, or the frame rendered again reads or writes the
// half its history is in: the moments' or the denoiser classification's,
// which the submitted attempt's first filter pass wrote, here for slot 4,
// beyond the slot table's first word. The oracle is equivalence: a run
// with the unfinished attempt, with its light moved elsewhere, equals
// exactly the run without it, in the mask of the frame rendered again and
// the ones after. The light moves half a stripe before them; the control
// is that the frame rendered again takes the slot's history (`carried`).
#[test]
fn the_shadow_mask_survives_an_unfinished_frame() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let at = |z: f32| Light {
        position: Vec3::new(0., 6., z),
        shape: LightShape::Point { radius: 0. },
        intensity: 60.,
        range: 20.,
        casts_shadow: true,
        ..Light::default()
    };
    let eye = Vec3::new(0., 9., 3.);
    let [one, two, three] = decoys(eye);
    let camera = camera(eye, Vec3::ZERO, size);
    let settings = settings(true);
    // With `attempt`, frame 3 is first rendered and its encoder dropped
    // (false) or submitted (true), and not finished.
    let run = |attempt: Option<bool>| {
        let (mut scene, ids) = scene(gpu, 6., &grate(), &[one, two, three, at(-0.3)]);
        let light = ids[3];
        let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
        let mut input = input(camera, None);
        let mut masks = Vec::new();
        let mut took = 0;
        for frame in 0..6 {
            input.camera_cut = frame == 0;
            if frame == 3 {
                scene.set_light(&queue, light, at(0.3)).unwrap();
            }
            if let Some(submitted) = attempt.filter(|_| frame == 3) {
                scene.set_light(&queue, light, at(1.2)).unwrap();
                let output = crate::view::targets::target(
                    &device,
                    "unfinished ray-traced shadow frame",
                    size,
                    crate::shading::gbuffer::COLOR,
                );
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.render(
                    &device,
                    &queue,
                    &mut encoder,
                    &mut scene,
                    &input,
                    &settings,
                    &output,
                    None,
                );
                if submitted {
                    queue.submit([encoder.finish()]);
                } else {
                    drop(encoder);
                }
                scene.set_light(&queue, light, at(0.3)).unwrap();
            }
            let observed = render(gpu, &mut renderer, &mut scene, &input, &settings);
            if frame == 3 {
                assert_eq!(observed.slot(light.index() as u32), 4);
                took = carried(gpu, &renderer, 4);
            }
            if frame >= 3 {
                masks.push(observed);
            }
        }
        (masks, took)
    };
    let (plain, took) = run(None);
    assert!(
        took > 100,
        "the moved light's history is taken at only {took} texels"
    );
    for submitted in [false, true] {
        let (attempted, _) = run(Some(submitted));
        for (frame, (plain, attempted)) in plain.iter().zip(&attempted).enumerate() {
            let [plain, attempted] = [plain, attempted]
                .map(|observed| observed.mask.as_ref().expect("the stage ran").clone());
            let differing = plain
                .0
                .chunks_exact(4)
                .zip(attempted.0.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(
                (differing, plain.1 == attempted.1),
                (0, true),
                "frame {} after an unfinished attempt (submitted: {submitted}): texels that differ from the run without it, and whether the slot tables match",
                frame + 3
            );
        }
    }
}

/// `depth_unpack` reproduces `-(view * unproject(ndc, z)).z` for infinite
/// reverse-Z perspective, finite reverse-Z perspective, jittered/off-center
/// perspective, and orthographic projections (including receivers behind the
/// camera's plane), and returns `[0.; 4]` to select the matrix fallback on
/// oblique projections.
#[test]
fn fast_linear_depth_unpack_matches_matrix_unprojection() {
    let view = glam::camera::rh::view::look_at_mat4(
        Vec3::new(3.5, 4.2, -7.1),
        Vec3::new(-1.0, 0.5, 2.0),
        Vec3::Y,
    );
    let check = |label: &str, projection: Mat4, zs: &[f32]| {
        let du = super::depth_unpack(projection);
        assert!(
            du[2] != 0. || du[3] != 0.,
            "{label}: expected fast unpack coefficients, got {du:?}"
        );
        let inv_vp = (projection * view).inverse();
        for &ndc_x in &[-0.85_f32, 0.0, 0.73] {
            for &ndc_y in &[-0.62_f32, 0.0, 0.91] {
                for &z in zs {
                    let h = inv_vp * glam::Vec4::new(ndc_x, ndc_y, z, 1.0);
                    let world = h.truncate() / h.w;
                    let expected = -(view * world.extend(1.0)).z;
                    let fast = (z * du[0] + du[1]) / (z * du[2] + du[3]);
                    let tol = 1e-4 * expected.abs().max(1.0);
                    assert!(
                        (fast - expected).abs() <= tol,
                        "{label} ndc=({ndc_x},{ndc_y}) z={z}: fast={fast} expected={expected}"
                    );
                }
            }
        }
    };

    // Infinite reverse-Z perspective.
    let persp = crate::perspective(0.9, 16. / 9., 0.1);
    check(
        "infinite perspective",
        persp,
        &[0.001, 0.01, 0.1, 0.5, 0.99],
    );

    // Jittered / off-center perspective (non-zero r0.z, r1.z).
    let mut jittered = persp;
    jittered.z_axis.x += 0.013;
    jittered.z_axis.y -= 0.019;
    check("jittered perspective", jittered, &[0.002, 0.05, 0.25, 0.85]);

    // Finite reverse-Z perspective (near=0.2, far=200.0).
    let (near, far) = (0.2_f32, 200.0_f32);
    let mut finite = persp;
    finite.z_axis.z = near / (far - near);
    finite.w_axis.z = (near * far) / (far - near);
    check("finite perspective", finite, &[0.001, 0.02, 0.2, 0.7, 0.99]);

    // Orthographic with near plane behind the camera (view_z spans +5..-40).
    let ortho = glam::camera::rh::proj::directx::orthographic(-10., 10., -6., 6., -5., 40.);
    check("orthographic", ortho, &[0.01, 0.1, 0.25, 0.5, 0.95]);

    // Oblique projection must request the matrix fallback ([0.; 4]).
    let mut oblique = persp;
    oblique.x_axis.z = 0.25;
    assert_eq!(super::depth_unpack(oblique), [0.; 4]);
}

/// At an odd, non-multiple-of-8 render size (`67×53`, reduced `34×27`) with a
/// 1-pixel thin feature crossing 8×8 upsample workgroup borders, the
/// single-layer (`upsample_single_layer = true`, `trace_directional_only = true`)
/// and multi-layer (`false`) pipelines produce bit-identical masks for the
/// directional light across every pixel, and the thin feature keeps its own
/// shadow while the floor behind it keeps its own.
#[test]
fn upsample_single_and_multi_layer_lds_match_at_odd_size_and_thin_features() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [67, 53];
    let cam = camera(THIN_EYE, THIN_EYE - Vec3::Z * THIN_DEPTH, size);
    let [width, height] = size.map(|side| side as f32);
    let bar_at = |columns: [u32; 2], rows: [u32; 2]| {
        let x =
            |c: u32| ((c as f32 + 0.5) / width * 2. - 1.) / cam.projection.x_axis.x * THIN_DEPTH;
        let y = |r: u32| {
            THIN_EYE.y
                + (1. - (r as f32 + 0.5) / height * 2.) / cam.projection.y_axis.y * THIN_DEPTH
        };
        let margin = 0.3 * 2. * THIN_DEPTH / (cam.projection.x_axis.x * width);
        let [left, right] = columns.map(x);
        let [top, bottom] = rows.map(y);
        Block::new(
            Vec3::new((left + right) / 2., (top + bottom) / 2., -0.005),
            Vec3::new(
                (right - left) / 2. + margin,
                (top - bottom) / 2. + margin,
                0.005,
            ),
            Mobility::Static,
        )
    };
    // A 1-pixel-wide vertical bar crossing the y=8, 16, 24, 32 upsample tile
    // borders at odd column 15 (on the right edge of tile x=1) and a 1-pixel
    // horizontal bar at odd row 31 (on the bottom edge of tile y=3), with a
    // top-down sun and a shade box directly above `vbar` (outside the camera
    // view of `vbar` and in front of the background wall at z = -THIN_DEPTH).
    let vbar = bar_at([15, 15], [10, 42]);
    let hbar = bar_at([20, 62], [31, 31]);
    let mut blocks = vec![
        Block::new(
            Vec3::new(0., THIN_EYE.y, -THIN_DEPTH),
            Vec3::new(12., 12., 0.1),
            Mobility::Static,
        ),
        vbar,
        hbar,
        Block::new(
            Vec3::new(
                vbar.centre.x,
                vbar.centre.y + vbar.half.y + 4.0,
                vbar.centre.z + 1.0,
            ),
            Vec3::new(vbar.half.x * 2.0, 0.1, 1.5),
            Mobility::Static,
        ),
    ];
    blocks.extend(grate().into_iter().map(|mut b| {
        b.centre = Vec3::new(b.centre.x, THIN_EYE.y + b.centre.z, -THIN_DEPTH + 2.0);
        b.half = Vec3::new(b.half.x, b.half.z, b.half.y);
        b
    }));
    let sun = DirectionalLight {
        direction: Vec3::new(0., -4., -1.).normalize(),
        illuminance: 3.,
        angular_diameter: 0.,
        shadow: Some(DirectionalShadow::DEFAULT),
        ..DirectionalLight::default()
    };
    let settings = settings(true);

    // Run 1: directional light alone -> trace_directional_only + upsample_single_layer.
    let (mut scene_one, _) = scene(gpu, 0.01, &blocks, &[]);
    let mut renderer_one = TestRenderer::for_test(&device, &queue, size, &settings);
    let mut frame_input = input(cam, Some(sun));
    frame_input.camera_cut = true;
    let one = render(
        gpu,
        &mut renderer_one,
        &mut scene_one,
        &frame_input,
        &settings,
    );
    assert_eq!(one.slot(SHADOW_MASK_DIRECTIONAL), 0);

    // Run 2: directional light + 4 local lights -> multi-word (active_words = 0b11)
    // so both trace_directional_only and upsample_single_layer are false.
    let [d0, d1, d2] = decoys(THIN_EYE);
    let extra = Light {
        position: Vec3::new(2., 2., -2.),
        shape: LightShape::Point { radius: 0. },
        intensity: 20.,
        range: 25.,
        casts_shadow: true,
        ..Light::default()
    };
    let (mut scene_all, _) = scene(gpu, 0.01, &blocks, &[d0, d1, d2, extra]);
    let mut renderer_all = TestRenderer::for_test(&device, &queue, size, &settings);
    let all = render(
        gpu,
        &mut renderer_all,
        &mut scene_all,
        &frame_input,
        &settings,
    );
    assert_eq!(all.slot(SHADOW_MASK_DIRECTIONAL), 0);

    let mut max_diff = 0u8;
    let mut differing = 0usize;
    let mut vbar_shadowed = 0usize;
    let mut floor_lit = 0usize;
    for y in 0..size[1] {
        for x in 0..size[0] {
            let a = one.mask(0, [x, y]);
            let b = all.mask(0, [x, y]);
            let diff = a.abs_diff(b);
            max_diff = max_diff.max(diff);
            if diff != 0 {
                differing += 1;
            }
            if x == 15 && (10..=40).contains(&y) && a <= 32 {
                vbar_shadowed += 1;
            }
            if x == 14 && (10..=40).contains(&y) && a >= 240 {
                floor_lit += 1;
            }
        }
    }
    assert!(
        max_diff <= SHAPE_ROUNDING && differing <= 16,
        "single-layer and multi-layer directional shadow masks diverge at {}×{}: max_diff={max_diff}, differing={differing}",
        size[0],
        size[1]
    );
    assert!(
        vbar_shadowed > 20 && floor_lit > 20,
        "expected thin bar shadowed ({vbar_shadowed}) beside lit background ({floor_lit})"
    );
}

/// Step-sized filter LDS halos (`10×10` for step 1, `12×12` for step 2,
/// `16×16` for step 4) are invariant across 8×8 half-resolution tile
/// boundaries: shifting the view by 4 full-resolution pixels (2 tracing
/// texels) moves grate shadows across tile edges without changing any
/// interior pixel at `Low` (steps 1, 2) or `High` (steps 1, 2, 4).
#[test]
fn step_sized_filter_lds_halos_are_tile_border_invariant() {
    let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [128, 128];
    let light = Light {
        position: Vec3::new(0., 6., -0.3),
        shape: LightShape::Point { radius: 0. },
        intensity: 60.,
        range: 20.,
        casts_shadow: true,
        ..Light::default()
    };
    let height = 9.;
    let fov = 0.9_f32;
    let looking_down = |x: f32| Camera {
        view: glam::camera::rh::view::look_at_mat4(
            Vec3::new(x, height, 0.),
            Vec3::new(x, 0., 0.),
            Vec3::NEG_Z,
        ),
        projection: crate::perspective(fov, 1., 0.1),
        eye: Vec3::new(x, height, 0.),
    };
    let pixels_per_metre = size[1] as f32 / (2. * height * (fov / 2.).tan());
    let cam_a = looking_down(0.);
    let cam_b = looking_down(4. / pixels_per_metre);
    let (mut scene, ids) = scene(gpu, 6., &grate(), &[light]);
    let key = ids[0].index() as u32;

    for (quality, reach) in [
        (settings::RayTracedShadowQuality::Low, 2 * 12u32),
        (settings::RayTracedShadowQuality::High, 2 * 16u32),
    ] {
        let mut s = settings(true);
        s.ray_traced_shadow_quality = quality;
        let mut renderer_a = TestRenderer::for_test(&device, &queue, size, &s);
        let mut in_a = input(cam_a, None);
        in_a.camera_cut = true;
        let obs_a = render(gpu, &mut renderer_a, &mut scene, &in_a, &s);

        let mut renderer_b = TestRenderer::for_test(&device, &queue, size, &s);
        let mut in_b = input(cam_b, None);
        in_b.camera_cut = true;
        let obs_b = render(gpu, &mut renderer_b, &mut scene, &in_b, &s);

        let slot_a = obs_a.slot(key);
        let slot_b = obs_b.slot(key);
        let mut compared = 0usize;
        let mut edges = 0usize;
        let mut max_diff = 0u8;
        let mut differing = 0usize;
        for y in reach..size[1] - reach {
            for x in reach..size[0] - 4 - reach {
                let on_floor = obs_b
                    .position(&cam_b, [x, y])
                    .is_some_and(|p| p.y.abs() < 1e-3);
                if !on_floor {
                    continue;
                }
                let a = obs_a.mask(slot_a, [x + 4, y]);
                let b = obs_b.mask(slot_b, [x, y]);
                let diff = a.abs_diff(b);
                max_diff = max_diff.max(diff);
                if diff != 0 {
                    differing += 1;
                }
                if (1..254).contains(&b) {
                    edges += 1;
                }
                compared += 1;
            }
        }
        assert!(
            max_diff <= 1 && differing <= 8,
            "{quality:?}: shifted pixels diverge across 8×8 tile boundary (max_diff={max_diff}, differing={differing}/{compared})"
        );
        assert!(
            compared > 1000 && edges > 50,
            "{quality:?}: insufficient interior coverage ({compared} pixels, {edges} penumbra)"
        );
    }
}

// Vertical hard sunlight projects a blocker above the camera onto
// exactly its own footprint. The two edges split the middle 2x2 block,
// exposing a swapped subpixel turn even if four-frame totals agree.
#[test]
fn each_shadow_ray_follows_its_floor_pixel() {
    let Some((device, queue)) = test_support::ray_tracing_device(|l| l) else {
        return;
    };
    let gpu = (&device, &queue);
    let size = [18, 18];
    let settings = settings(true);
    let mut renderer = TestRenderer::for_test(&device, &queue, size, &settings);
    let eye = 2. * Vec3::Y;
    let cam = Camera {
        eye,
        view: glam::camera::rh::view::look_at_mat4(eye, Vec3::ZERO, -Vec3::Z),
        projection: crate::perspective(std::f32::consts::FRAC_PI_2, 1., 0.1),
    };
    let sun = DirectionalLight {
        direction: -Vec3::Y,
        illuminance: 3.,
        shadow: Some(DirectionalShadow::DEFAULT),
        angular_diameter: 0.,
        ..Default::default()
    };
    let input = input(cam, Some(sun));
    let blocks = [Block::new(
        Vec3::new(-2., 4., -2.),
        Vec3::new(2., 0.25, 2.),
        Mobility::Static,
    )];
    let (mut scene, _) = scene(gpu, 8., &blocks, &[]);
    // The floor is one plane, all receivers eligible. The turn starts
    // top left, visits its opposite, then the other diagonal.
    for (tick, [dx, dy]) in [[0, 0], [1, 1], [1, 0], [0, 1]].into_iter().enumerate() {
        let frame = render(gpu, &mut renderer, &mut scene, &input, &settings);
        let slot = frame.slot(SHADOW_MASK_DIRECTIONAL);
        for y in (0..size[1]).step_by(2) {
            for x in (0..size[0]).step_by(2) {
                let clear = x + dx >= 9 || y + dy >= 9;
                assert_eq!(
                    frame.hit(slot, [x, y]),
                    clear,
                    "tick {tick} ray from ({},{})",
                    x + dx,
                    y + dy
                );
            }
        }
    }
}

mod toon_tests {
    use super::*;

    #[test]
    fn a_plate_beyond_the_cascades_blocks_the_band_and_rim() {
        let Some((device, queue)) = test_support::ray_tracing_device(|limits| limits) else {
            return;
        };
        let gpu = (&device, &queue);
        let size = [256, 192];
        let camera = camera(Vec3::new(0., 7., 7.), Vec3::ZERO, size);
        let block = Block::new(
            Vec3::new(0., 4., -2.),
            Vec3::new(3., 0.1, 2.5),
            Mobility::Static,
        );
        let mut ground = quad(8., false);
        ground.materials[0] = crate::asset::Material {
            base: [1.; 4],
            metallic: 0.,
            specular: 0.,
            toon: Some(crate::ToonShading {
                rim_color: [1.; 3],
                ..Default::default()
            }),
            ..Default::default()
        };
        let (mut scene, _) = with_floor(gpu, ground, &[block], &[]);
        let sun = DirectionalLight {
            direction: Vec3::new(0.3, -1., 0.8),
            shadow: Some(DirectionalShadow {
                distance: 1.,
                cascades: 1,
            }),
            angular_diameter: 0.,
            ..Default::default()
        };
        let to_sun = -sun.direction.as_dvec3().normalize();
        let samples = lit_with_and_without(
            gpu,
            (&mut scene, &input(camera, Some(sun))),
            size,
            |position| {
                occluded(&[block], position, to_sun, (0.01, f64::from(f32::MAX))).map(|o| !o)
            },
        );
        assert_rays_alone_shadow(&samples, "toon directional light beyond cascades");
    }
}
