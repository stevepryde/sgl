// SPDX-License-Identifier: MIT OR Apache-2.0
//! Everything holding a reference to a size-dependent view is replaced
//! together at resize. Programs, meshes, material groups and shadows survive.

use super::{B, DEPTH, HDR, MAIN, MIRROR, Programs, Resources, bind, target};
use crate::Settings;
use wgpu::{BindGroup, Device, RenderPipeline, TextureView};

pub(crate) struct ViewBindings {
    pub sky: BindGroup,
    pub geometry: BindGroup,
}

impl Resources {
    fn view(
        &self,
        device: &Device,
        programs: &pipelines::View,
        i: usize,
        planes: Option<[&TextureView; 2]>,
    ) -> ViewBindings {
        let uniform = || self.params[i].as_entire_binding();
        let mut data = vec![
            (0, uniform()),
            (1, B::Sampler(&self.linear)),
            (2, B::TextureView(&self.sm)),
            (3, B::Sampler(&self.cmp)),
            (4, self.lamps.as_entire_binding()),
            (5, B::TextureView(&self.grid)),
        ];
        if let Some([ocean, secondary]) = planes {
            data.extend([(6, B::TextureView(ocean)), (7, B::TextureView(secondary))]);
        }
        ViewBindings {
            sky: bind(device, &programs.sky, &[(0, uniform())]),
            geometry: bind(device, &programs.opaque, &data),
        }
    }
}

use super::pipelines;

pub(crate) struct Reflection {
    pub color: TextureView,
    pub bindings: ViewBindings,
}

pub(crate) struct Reflections {
    pub views: [Reflection; 2],
    pub depth: TextureView,
    pub opaque: TextureView,
    pub ocean: BindGroup,
}

impl Reflections {
    fn new(
        device: &Device,
        water: &pipelines::Water,
        res: &Resources,
        coast: &TextureView,
        settings: Settings,
    ) -> Self {
        let (w, h) = (settings.width, settings.height);
        let views = std::array::from_fn(|i| Reflection {
            color: target(device, w, h, 1, HDR, 1),
            bindings: res.view(device, &water.mirror, MIRROR + i, None),
        });
        let depth = target(device, w, h, 1, DEPTH, 1);
        let opaque = target(device, w, h, 1, HDR, 1);
        let ocean = bind(
            device,
            &water.ocean,
            &[
                (0, res.params[MAIN].as_entire_binding()),
                (1, B::Sampler(&res.linear)),
                (2, B::TextureView(&res.sm)),
                (3, B::Sampler(&res.cmp)),
                (6, B::TextureView(&views[0].color)),
                (8, B::TextureView(&opaque)),
                (9, B::TextureView(coast)),
            ],
        );
        Self {
            views,
            depth,
            opaque,
            ocean,
        }
    }
}

pub(crate) struct Quad {
    pub program: RenderPipeline,
    pub group: BindGroup,
    pub output: TextureView,
    pub add: bool,
}

pub(crate) struct Targets {
    pub width: u32,
    pub height: u32,
    pub main: ViewBindings,
    pub ms: TextureView,
    pub depth: TextureView,
    pub hdr: TextureView,
    pub reflections: Option<Reflections>,
    pub post: Vec<Quad>,
    pub display: BindGroup,
}

impl Targets {
    pub fn new(device: &Device, p: &Programs, res: &Resources, settings: Settings) -> Self {
        let (width, height) = (settings.width, settings.height);
        let reflections = p
            .water
            .as_ref()
            .zip(res.ocean.as_ref())
            .map(|(water, ocean)| Reflections::new(device, water, res, &ocean.coast, settings));
        // On dry scenes the compiler drops both sample operations. Keep
        // the same explicit layout with the already resident probe texture.
        let planes = reflections
            .as_ref()
            .map_or([&res.grid; 2], |r| [&r.views[0].color, &r.views[1].color]);
        let main = res.view(device, &p.main, MAIN, Some(planes));
        let ms = target(device, width, height, 1, HDR, 4);
        let depth = target(device, width, height, 1, DEPTH, 4);
        let hdr = target(device, width, height, 1, HDR, 1);
        let (post, display) = post_chain(device, p, res, &hdr, width, height);
        Self {
            width,
            height,
            main,
            ms,
            depth,
            hdr,
            reflections,
            post,
            display,
        }
    }
}

fn post_chain(
    device: &Device,
    p: &Programs,
    res: &Resources,
    hdr: &TextureView,
    w: u32,
    h: u32,
) -> (Vec<Quad>, BindGroup) {
    let ao = target(device, w.div_ceil(2), h.div_ceil(2), 1, HDR, 1);
    let composed = target(device, w, h, 1, HDR, 1);
    let frame = || (0, res.params[MAIN].as_entire_binding());
    let mut post = vec![
        Quad {
            program: p.ao.clone(),
            group: bind(device, &p.ao, &[frame(), (8, B::TextureView(hdr))]),
            output: ao.clone(),
            add: false,
        },
        Quad {
            program: p.compose.clone(),
            group: bind(
                device,
                &p.compose,
                &[
                    frame(),
                    (1, B::Sampler(&res.linear)),
                    (8, B::TextureView(hdr)),
                    (13, B::TextureView(&ao)),
                ],
            ),
            output: composed.clone(),
            add: false,
        },
    ];
    // Five bloom scales. Alpha carries log luminance through both sweeps.
    let mips: Vec<_> = (1..=5)
        .map(|i| target(device, (w >> i).max(1), (h >> i).max(1), 1, HDR, 1))
        .collect();
    let mut quad = |program: &RenderPipeline, src: &TextureView, output: &TextureView, add| {
        post.push(Quad {
            program: program.clone(),
            group: bind(
                device,
                program,
                &[(14, B::TextureView(src)), (16, B::Sampler(&res.linear))],
            ),
            output: output.clone(),
            add,
        });
    };
    quad(&p.meter, &composed, &mips[0], false);
    for pair in mips.windows(2) {
        quad(&p.reduce, &pair[0], &pair[1], false);
    }
    for pair in mips.windows(2).rev() {
        quad(&p.upsample, &pair[1], &pair[0], true);
    }
    let display = bind(
        device,
        &p.display,
        &[
            (14, B::TextureView(&composed)),
            (15, B::TextureView(&mips[0])),
            (16, B::Sampler(&res.linear)),
        ],
    );
    (post, display)
}
