//! AMD's FidelityFX shadow denoiser over every slot of the ray-traced
//! shadow stage that holds a light, as Wicked Engine runs it over its
//! first four lights (2ff1d9e `Postprocess_RTShadow`, wiRenderer.cpp
//! 15629–15831): tile classification against the previous frame's moments
//! and the reprojected history, then edge-stopping filter passes at step
//! sizes 1, 2 and 4, the last recovering contrast, over the 8×8 groups the
//! classification lists, those with a lane that is not cleared (lit or
//! shadowed throughout), where Wicked's cover the tracing resolution and
//! skip the cleared tiles in each pass; the classification writes a
//! cleared group what the passes wrote it (#1079). A chain of passes runs
//! for each word of the slot table (four slots, a layer of the mask) that
//! holds a light, with targets of its own; one invocation a pixel covers
//! the word's slots, a slot a lane, sharing the depth, normals and their
//! weights, where Wicked dispatches each light apart. Wicked blends its
//! other lights temporally alone, which leaves a soft light's shadow grain;
//! here no slot is left so (D-101). How many lanes and passes is the
//! word's `Shape`, from `Settings::ray_traced_shadow_quality`; one port
//! serves every shape, its lanes the program's
//! (traced_denoise_lanes_*.wgsl), its passes pipeline constants and its
//! word a uniform of the chain's.
use super::{Pass, texture};
use crate::settings::RayTracedShadowQuality;
use crate::shading::{self, shadow_mask};
use crate::view::compile::{Compiled, Compiler, Creation, Creator};
use crate::view::compute_groups::ComputeGroups;

/// The entry points the denoiser's pipelines are created with.
pub(crate) const TILE_CLASSIFICATION_ENTRY: &str = "traced_denoise_tile_classification";
pub(crate) const FILTER_ENTRY: &str = "traced_denoise_filter";
/// The slot table's words (`SHADOW_MASK_LAYERS`), a chain each.
pub(super) const WORDS: usize = shadow_mask::LAYERS as usize;
/// Each chain's bind groups: one for each half of the history pair.
const GROUPS: usize = 2;
/// The frames a word's targets outlive its last light: a word that has
/// held no light for this many frames lets go of them, and makes them
/// again, its history restarting, when a light next takes one of its
/// slots, as any newcomer's does. Two seconds at 60 frames a second, the
/// keep window an idle reflected view's targets have (D-77), so a light
/// that leaves the atlas's ranking for a moment reallocates nothing
/// (D-146).
pub(super) const IDLE_FRAMES: u32 = 120;
/// The moments' layers: each slot's mean, variance and temporal sample
/// count, a layer each, a slot a channel (D-146).
const MOMENT_LAYERS: u32 = 3;

static UTIL: shading::Module = shading::Module {
    name: "ffx_denoiser_shadows_util",
    source: sgl_post_fx::embed_wgsl!("ffx_denoiser_shadows_util.wgsl"),
    deps: &[],
};
static FFX_TILE_CLASSIFICATION: shading::Module = shading::Module {
    name: "ffx_denoiser_shadows_tileclassification",
    source: sgl_post_fx::embed_wgsl!("ffx_denoiser_shadows_tileclassification.wgsl"),
    deps: &[&UTIL],
};
static FFX_FILTER: shading::Module = shading::Module {
    name: "ffx_denoiser_shadows_filter",
    source: sgl_post_fx::embed_wgsl!("ffx_denoiser_shadows_filter.wgsl"),
    deps: &[&UTIL],
};
/// The passes' reading of the trace's half-resolution depth and normals for
/// AMD's callbacks, and the scratch layout's pack and unpack.
static COMMON: shading::Module = shading::Module {
    name: "traced_denoise_common",
    source: sgl_post_fx::embed_wgsl!("traced_denoise_common.wgsl"),
    deps: &[&super::COMMON],
};
/// The lanes a program's invocation filters: a word's four slots, or its
/// first.
static LANES_FOUR: shading::Module = shading::Module {
    name: "traced_denoise_lanes_four",
    source: sgl_post_fx::embed_wgsl!("traced_denoise_lanes_four.wgsl"),
    deps: &[],
};
static LANES_ONE: shading::Module = shading::Module {
    name: "traced_denoise_lanes_one",
    source: sgl_post_fx::embed_wgsl!("traced_denoise_lanes_one.wgsl"),
    deps: &[],
};
/// The tile classification and the filter, with four lanes and with one:
/// one source each, its lanes its program's.
pub(crate) static TILE_CLASSIFICATION_FOUR: shading::Module = shading::Module {
    name: "traced_denoise_tileclassification_four",
    source: sgl_post_fx::embed_wgsl!("traced_denoise_tileclassification.wgsl"),
    deps: &[
        &FFX_TILE_CLASSIFICATION,
        &shading::SHADOW_MASK_SLOTS,
        &COMMON,
        &LANES_FOUR,
    ],
};
pub(crate) static TILE_CLASSIFICATION_ONE: shading::Module = shading::Module {
    name: "traced_denoise_tileclassification_one",
    source: sgl_post_fx::embed_wgsl!("traced_denoise_tileclassification.wgsl"),
    deps: &[
        &FFX_TILE_CLASSIFICATION,
        &shading::SHADOW_MASK_SLOTS,
        &COMMON,
        &LANES_ONE,
    ],
};
pub(crate) static FILTER_FOUR: shading::Module = shading::Module {
    name: "traced_denoise_filter_four",
    source: sgl_post_fx::embed_wgsl!("traced_denoise_filter.wgsl"),
    deps: &[&FFX_FILTER, &COMMON, &LANES_FOUR],
};
pub(crate) static FILTER_ONE: shading::Module = shading::Module {
    name: "traced_denoise_filter_one",
    source: sgl_post_fx::embed_wgsl!("traced_denoise_filter.wgsl"),
    deps: &[&FFX_FILTER, &COMMON, &LANES_ONE],
};

/// The lanes of the denoiser's programs: a word's first slot alone, or its
/// four slots, a lane each (traced_denoise_lanes_*.wgsl).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lanes {
    One,
    Four,
}

/// What a word's chain runs in a frame: its lanes, and its filter passes,
/// at steps 1, 2 and 4 in turn, the last final. High runs three passes, as
/// Wicked runs AMD's denoiser, Low two; each takes four lanes, or one where
/// only the word's first slot holds a light, which leaves that slot's
/// result as four lanes leave it, at less cost (the architecture's
/// Ray-traced shadows, RD-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub lanes: Lanes,
    pub passes: u32,
}

impl Shape {
    /// The filter passes at `quality` (resolved).
    fn passes(quality: RayTracedShadowQuality) -> u32 {
        match quality {
            RayTracedShadowQuality::Low => 2,
            RayTracedShadowQuality::High | RayTracedShadowQuality::Preset => 3,
        }
    }

    /// The shapes `quality` (resolved) takes, as its frames' slots decide.
    fn all(quality: RayTracedShadowQuality) -> [Self; 2] {
        let passes = Self::passes(quality);
        [Lanes::Four, Lanes::One].map(|lanes| Self { lanes, passes })
    }

    /// The shape at `quality`, which the effective configuration resolved
    /// (Low or High), of a word of the slot table that holds `lights`;
    /// none where it holds no light, which nothing then reads.
    pub fn of(quality: RayTracedShadowQuality, lights: [u32; 4]) -> Option<Self> {
        debug_assert_ne!(
            quality,
            RayTracedShadowQuality::Preset,
            "the effective quality is resolved"
        );
        let held = |key: &u32| *key != shadow_mask::SHADOW_MASK_EMPTY;
        let lanes = if lights[1..].iter().any(held) {
            Lanes::Four
        } else if held(&lights[0]) {
            Lanes::One
        } else {
            return None;
        };
        Some(Self {
            lanes,
            passes: Self::passes(quality),
        })
    }
}

/// The format of the tracing pixels' shading normals the trace writes for
/// the denoiser.
pub(super) const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// The denoiser's targets at one tracing size: each 8×4 tile's hit masks,
/// a layer a word, and each tracing pixel's shading normal, which the
/// trace writes; the denoised visibility, four words a tracing pixel, word
/// w its slots 4w to 4w + 3 as the trace packs them, which the upsample
/// reads; the filter passes' tile list and indirect dispatches, which the
/// tile classification fills (traced_denoise_common.wgsl); and each word's
/// own targets, made when the word comes to hold a light and let go
/// `IDLE_FRAMES` frames after it last held one, so that a frame whose
/// lights fill one word holds one word's.
pub(super) struct Targets {
    reduced: [u32; 2],
    pub tiles: wgpu::TextureView,
    pub normal: wgpu::TextureView,
    pub denoised: wgpu::Buffer,
    /// The 8×8 groups each word's filter passes run over: a count a word,
    /// then room for every group of the tracing resolution a word.
    filter_tiles: wgpu::Buffer,
    /// Each word's filter passes' indirect dispatch over its listed groups
    /// (`FILTER_DISPATCH`).
    filter_groups: wgpu::Buffer,
    /// Wicked's scratch half A, which a word's passes write and read
    /// within its own chain alone, so the words, filtered one after
    /// another, share it.
    scratch: wgpu::TextureView,
    words: [Option<WordTargets>; WORDS],
    /// The frames since each word last held a light.
    idle: [u32; WORDS],
}

/// A word's filter passes' indirect dispatch as a frame begins, before its
/// tile classification lists a group: no workgroups, which the
/// classification raises to rows of the listed groups
/// (traced_denoise_tileclassification.wgsl
/// `FFX_DNSR_Shadows_WriteMetadata`), in a word of padding's company, so a
/// word's arguments lie `FILTER_DISPATCH_SIZE` bytes after the last's.
const FILTER_DISPATCH: [u32; 4] = [0, 0, 1, 0];
const FILTER_DISPATCH_SIZE: u64 = std::mem::size_of::<[u32; 4]>() as u64;

/// A word's targets: each 8×8 group's metadata; the reprojected and
/// filtered visibility and variance, packed as Wicked's two scratch halves
/// (A, the words' shared `Targets::scratch`, and B, which keeps the first
/// filter pass's result for the next frame's tile classification), B a
/// pair whose halves alternate with the
/// moments', so that a frame rendered again reads the history its last
/// finished frame left (the History contract); the moments' pair, a layer
/// a moment (`MOMENT_LAYERS`); and the uniform that names the word to the
/// passes. The metadata, halves and moments hold the word's slots in a
/// texel's channels. Both shapes share them, so a slot's history continues
/// from a frame of one shape to the next of another. 80 bytes a tracing
/// texel: about 41 MB at 1920×1080.
struct WordTargets {
    metadata: wgpu::TextureView,
    history: [wgpu::TextureView; 2],
    moments: [wgpu::TextureView; 2],
    word: wgpu::Buffer,
}

impl WordTargets {
    fn new(device: &wgpu::Device, reduced: [u32; 2], word: usize) -> Self {
        let [width, height] = reduced;
        let half = |label| texture(device, label, reduced, 4, wgpu::TextureFormat::R32Uint);
        Self {
            metadata: texture(
                device,
                "ray-traced shadow tile metadata",
                [width.div_ceil(8), height.div_ceil(8)],
                1,
                wgpu::TextureFormat::Rgba32Uint,
            ),
            history: [0, 1].map(|_| half("ray-traced shadow denoise history")),
            moments: [0, 1].map(|_| {
                texture(
                    device,
                    "ray-traced shadow moments",
                    reduced,
                    MOMENT_LAYERS,
                    wgpu::TextureFormat::Rgba16Float,
                )
            }),
            word: wgpu::util::DeviceExt::create_buffer_init(
                device,
                &wgpu::util::BufferInitDescriptor {
                    label: Some("ray-traced shadow denoise word"),
                    contents: bytemuck::bytes_of(&[word as u32, 0, 0, 0]),
                    usage: wgpu::BufferUsages::UNIFORM,
                },
            ),
        }
    }
}

impl Targets {
    pub fn new(device: &wgpu::Device, reduced: [u32; 2]) -> Self {
        let [width, height] = reduced;
        Self {
            reduced,
            tiles: texture(
                device,
                "ray-traced shadow tiles",
                [width.div_ceil(8), height.div_ceil(4)],
                shadow_mask::LAYERS,
                wgpu::TextureFormat::Rgba32Uint,
            ),
            normal: texture(
                device,
                "ray-traced shadow normals",
                reduced,
                1,
                NORMAL_FORMAT,
            ),
            denoised: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("ray-traced shadow denoised"),
                    size: u64::from(width) * u64::from(height) * 4 * WORDS as u64,
                    usage: wgpu::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                },
            ),
            filter_tiles: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("ray-traced shadow filter tiles"),
                    size: (1 + u64::from(width.div_ceil(8)) * u64::from(height.div_ceil(8)))
                        * 4
                        * WORDS as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            filter_groups: crate::counters::buffer(
                device,
                &wgpu::BufferDescriptor {
                    label: Some("ray-traced shadow filter dispatches"),
                    size: FILTER_DISPATCH_SIZE * WORDS as u64,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::INDIRECT
                        | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            scratch: texture(
                device,
                "ray-traced shadow denoise scratch",
                reduced,
                4,
                wgpu::TextureFormat::R32Uint,
            ),
            words: Default::default(),
            idle: [0; WORDS],
        }
    }

    /// Makes word `word`'s targets, where it has none: before a frame in
    /// which it holds a light encodes its chain.
    pub fn hold(&mut self, device: &wgpu::Device, word: usize) {
        let reduced = self.reduced;
        self.idle[word] = 0;
        self.words[word].get_or_insert_with(|| WordTargets::new(device, reduced, word));
    }

    /// Empties every word's list of the groups its filter passes run over,
    /// before a frame's tile classifications fill them: the queue's writes
    /// land before the frame's commands run.
    pub fn empty_filter_lists(&self, queue: &wgpu::Queue) {
        crate::counters::write_buffer(
            queue,
            &self.filter_tiles,
            0,
            bytemuck::bytes_of(&[0u32; WORDS]),
        );
        crate::counters::write_buffer(
            queue,
            &self.filter_groups,
            0,
            bytemuck::bytes_of(&[FILTER_DISPATCH; WORDS]),
        );
    }

    /// Counts a frame in which word `word` holds no light, and lets go of
    /// its targets once it has held none for `IDLE_FRAMES` frames: whether
    /// it let go of them in this one, so that the groups binding them are
    /// forgotten too (`Denoiser::forget_word`).
    pub fn idle(&mut self, word: usize) -> bool {
        self.idle[word] = self.idle[word].saturating_add(1);
        self.idle[word] >= IDLE_FRAMES && self.words[word].take().is_some()
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
impl Targets {
    /// Word `word`'s moments' half `half` of the pair, where it has
    /// targets: its slots' means, variances and temporal sample counts, a
    /// layer each, a slot a channel.
    pub fn moments(&self, word: usize, half: usize) -> Option<&wgpu::TextureView> {
        Some(&self.words[word].as_ref()?.moments[half])
    }
}

/// What the denoiser reads beyond its own targets.
pub(super) struct Inputs<'a> {
    /// The G-buffer's depth, which the tile classification reprojects.
    pub depth: &'a wgpu::TextureView,
    pub motion: &'a wgpu::TextureView,
    /// The tracing resolution's linear depth this frame and last.
    pub half_depth: &'a wgpu::TextureView,
    pub previous_depth: &'a wgpu::TextureView,
    pub params: &'a wgpu::Buffer,
    pub slot_table: &'a wgpu::Buffer,
    /// The half of the moments' and the filtered history's pairs this
    /// frame writes; it reads the other.
    pub current: usize,
}

/// A shape's passes: the tile classification and the filter passes, each
/// with a group for each word and half of the history pair.
struct Chain {
    classification: Pass,
    filters: Vec<Pass>,
}

impl Chain {
    fn new(creator: &Creator<'_>, shape: Shape) -> Creation<Self> {
        let (classification, filter) = match shape.lanes {
            Lanes::One => (&TILE_CLASSIFICATION_ONE, &FILTER_ONE),
            Lanes::Four => (&TILE_CLASSIFICATION_FOUR, &FILTER_FOUR),
        };
        let last = shape.passes - 1;
        let flag = |on: bool| f64::from(u8::from(on));
        let groups = WORDS * GROUPS;
        let classification = Pass::new(
            creator,
            classification,
            TILE_CLASSIFICATION_ENTRY,
            &[],
            groups,
        );
        let filters = Creation::all((0..shape.passes).map(|pass| {
            Pass::new(
                creator,
                filter,
                FILTER_ENTRY,
                &[
                    ("filter_step", f64::from(1u32 << pass)),
                    ("filter_final", flag(pass == last)),
                ],
                groups,
            )
        }));
        classification
            .zip(filters)
            .map(|(classification, filters)| Self {
                classification,
                filters,
            })
    }
}

/// The denoiser's passes for each shape of the qualities its frames took,
/// made in the first frame at the quality: both shapes it may take, so
/// that a light that joins or leaves a word makes no pipeline.
#[derive(Default)]
pub(super) struct Denoiser {
    chains: Vec<(Shape, Compiled<Chain>)>,
    linear: Option<wgpu::Sampler>,
}

impl Denoiser {
    /// Makes the passes of every shape `quality` (resolved) takes, each a
    /// compile job in a planning pass: whether it has them all.
    pub fn prepare(&mut self, compiler: &Compiler, quality: RayTracedShadowQuality) -> bool {
        let mut ready = true;
        for shape in Shape::all(quality) {
            if !self.chains.iter().any(|(made, _)| *made == shape) {
                self.chains.push((shape, Compiled::default()));
            }
            let (_, chain) = self
                .chains
                .iter_mut()
                .find(|(made, _)| *made == shape)
                .unwrap();
            ready &= chain
                .get(compiler, "ray-traced shadow denoiser", || {
                    move |creator: &Creator<'_>| Chain::new(creator, shape)
                })
                .is_some();
        }
        ready
    }

    /// Lets go of every shape's bind groups, which hold the targets they
    /// bound, as the stage's targets are made anew.
    pub fn forget_groups(&mut self) {
        for word in 0..WORDS {
            self.forget_word(word);
        }
    }

    /// Lets go of every shape's bind groups of word `word`, which hold its
    /// targets, as the word lets go of them (`Targets::idle`).
    pub fn forget_word(&mut self, word: usize) {
        for chain in self
            .chains
            .iter_mut()
            .filter_map(|(_, chain)| chain.ready_mut())
        {
            for pass in std::iter::once(&mut chain.classification).chain(&mut chain.filters) {
                for group in &mut pass.groups[word * GROUPS..(word + 1) * GROUPS] {
                    group.forget();
                }
            }
        }
    }

    /// Every bind group its chains keep.
    #[cfg(all(test, not(target_arch = "wasm32")))]
    pub fn cached_groups(&self) -> impl Iterator<Item = &wgpu::BindGroup> {
        self.chains
            .iter()
            .filter_map(|(_, chain)| chain.ready())
            .flat_map(|chain| std::iter::once(&chain.classification).chain(&chain.filters))
            .flat_map(|pass| &pass.groups)
            .filter_map(super::CachedGroup::cached)
    }

    /// Denoises the traced visibility of word `word`'s slots, at `shape`,
    /// whose tiles `targets` holds, into its word of the denoised
    /// visibility; its passes are `prepare`'s and its targets `hold`'s.
    /// The classification and the filters are dispatches of the stage's
    /// run (`passes`), each in its timing group; the filters' over the
    /// groups the classification lists, whose lists the frame emptied
    /// (`Targets::empty_filter_lists`).
    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        passes: &mut ComputeGroups<'_>,
        (word, shape): (usize, Shape),
        targets: &Targets,
        inputs: &Inputs<'_>,
    ) {
        let chain = self
            .chains
            .iter_mut()
            .find_map(|(made, chain)| (*made == shape).then_some(chain))
            .and_then(Compiled::ready_mut)
            .expect("the shape's passes are prepared");
        let resource = wgpu::BindingResource::TextureView;
        let (current, previous) = (inputs.current, 1 - inputs.current);
        let [width, height] = targets.reduced;
        let own = targets.words[word]
            .as_ref()
            .expect("the word's targets are held");
        let group = word * GROUPS + current;
        let (scratch_a, scratch_b) = (&targets.scratch, &own.history[current]);
        let linear = self.linear.get_or_insert_with(|| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("ray-traced shadow moments linear"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                address_mode_w: wgpu::AddressMode::ClampToEdge,
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            })
        });
        let classification = chain.classification.groups[group].get(
            device,
            "ray-traced shadow tile classification",
            &[
                (0, resource(inputs.depth)),
                (1, resource(&targets.normal)),
                (2, resource(&targets.tiles)),
                (3, resource(&own.moments[previous])),
                (4, resource(&own.history[previous])),
                (5, resource(inputs.previous_depth)),
                (6, resource(inputs.motion)),
                (7, inputs.params.as_entire_binding()),
                (8, inputs.slot_table.as_entire_binding()),
                (9, resource(&own.metadata)),
                (10, resource(scratch_a)),
                (11, resource(&own.moments[current])),
                (12, resource(inputs.half_depth)),
                (13, own.word.as_entire_binding()),
                (14, wgpu::BindingResource::Sampler(linear)),
                (15, resource(scratch_b)),
                (16, targets.denoised.as_entire_binding()),
                (17, targets.filter_tiles.as_entire_binding()),
                (18, targets.filter_groups.as_entire_binding()),
            ],
        );
        {
            let compute = passes.group("ray-traced shadow tile classification");
            compute.set_pipeline(&chain.classification.pipeline);
            compute.set_bind_group(0, classification, &[]);
            compute.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        // Pass 0 filters A into this frame's B, which the next frame's
        // classification reads as its history, and each pass after it the
        // half the one before wrote into the other, the last into the
        // denoised words, binding as its history the half it does not
        // write; each over the groups the classification listed, which
        // wrote the others what the passes would have.
        for (index, pass) in chain.filters.iter_mut().enumerate() {
            let (input, history) = if index % 2 == 0 {
                (scratch_a, scratch_b)
            } else {
                (scratch_b, scratch_a)
            };
            let group = pass.groups[group].get(
                device,
                "ray-traced shadow filter",
                &[
                    (1, resource(&targets.normal)),
                    (2, resource(&own.metadata)),
                    (3, resource(input)),
                    (4, inputs.params.as_entire_binding()),
                    (5, resource(history)),
                    (6, targets.denoised.as_entire_binding()),
                    (7, resource(inputs.half_depth)),
                    (8, own.word.as_entire_binding()),
                    (9, targets.filter_tiles.as_entire_binding()),
                ],
            );
            let compute = passes.group("ray-traced shadow filter");
            compute.set_pipeline(&pass.pipeline);
            compute.set_bind_group(0, group, &[]);
            compute.dispatch_workgroups_indirect(
                &targets.filter_groups,
                word as u64 * FILTER_DISPATCH_SIZE,
            );
        }
    }
}
