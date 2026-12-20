// SPDX-License-Identifier: MIT OR Apache-2.0
//! A caller-driven forward renderer for native wgpu and browser WebGPU.
//!
//! Build a [`Scene`], upload it once with [`Renderer::new`], then record one
//! [`Renderer::encode`] per submission. The caller owns the presentation target,
//! command encoder, queue, and any timing/readback work.

mod gpu;
mod renderer;
mod scene;
mod shader;
mod view;

pub use renderer::Renderer;
pub use scene::*;
pub use sgl_wgsl::{LoopError, SHADER_LOOP_BUDGET};
pub use wgpu;

/// Invalid inputs are reported before encoding. Device-specific errors use
/// the caller's wgpu error scopes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidInput(&'static str),
    InvalidStyle(String),
    StyleLoop(LoopError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(message) => f.write_str(message),
            Self::InvalidStyle(detail) => f.write_str(detail),
            Self::StyleLoop(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for Error {}
