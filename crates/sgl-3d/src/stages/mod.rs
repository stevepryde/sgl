//! The stages, one module each, in the order the renderer runs them
//! (`renderer/prepare_view.rs`, `renderer/view_stages.rs`). Each owns its pipelines, bind
//! groups, targets and history, and states what it reads, writes and
//! honours and its timing groups. Stages meet only through what the
//! renderer lends them (`view::frame::FrameContext`) and the values it
//! passes between them; no stage uses another. Two modules are not in the
//! frame's order: a probe capture's GGX prefilter (`probe_prefilter`) and
//! the diagnostics observation (`frame_probe`).
pub(crate) mod accumulate;
pub(crate) mod antialiasing;
pub(crate) mod cull;
pub(crate) mod deform;
pub(crate) mod depth_of_field;
pub(crate) mod dynamic_gi;
pub(crate) mod exposure;
pub(crate) mod fog;
#[cfg(feature = "diagnostics")]
pub(crate) mod frame_probe;
pub(crate) mod hdr_effect;
pub(crate) mod light_culling;
pub(crate) mod mip_chains;
pub(crate) mod motion_blur;
pub(crate) mod ocean;
pub(crate) mod opaque;
pub(crate) mod outline;
pub(crate) mod post;
pub(crate) mod prepare;
pub(crate) mod probe_prefilter;
pub(crate) mod ray_producers;
pub(crate) mod reflections;
pub(crate) mod shadows;
pub(crate) mod sky;
pub(crate) mod transparent;
pub(crate) mod water;
