//! Run the asset-free Velox GPU scenarios on SGL's browser WebGPU backend.
#![cfg(target_arch = "wasm32")]
#![allow(clippy::future_not_send)]

#[path = "support/checks.rs"]
mod checks;
#[path = "support/scene.rs"]
mod scene;

use checks::{Gpu, Outcome};
use std::fmt::Write as _;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub async fn run() -> String {
    match scenarios().await {
        Ok(report) => report,
        Err(error) => format!("FAIL setup: {error}\n"),
    }
}

async fn scenarios() -> Outcome {
    let instance = sgl_webgpu::instance(&wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await?;
    let gpu = Gpu::new(&adapter).await?;
    let mut report = String::new();
    record(&mut report, "sky", gpu.checked(gpu.sky()).await);
    record(
        &mut report,
        "moving foreground",
        gpu.checked(gpu.move_card()).await,
    );
    record(
        &mut report,
        "direct and indirect light",
        gpu.checked(gpu.lights()).await,
    );
    record(
        &mut report,
        "shadow invalidation",
        gpu.checked(gpu.shadows()).await,
    );
    record(
        &mut report,
        "odd dimension resize",
        gpu.checked(gpu.resize()).await,
    );
    record(
        &mut report,
        "bgra and srgb encoding",
        gpu.checked(gpu.encoding()).await,
    );
    record(
        &mut report,
        "tour water reflection",
        gpu.checked(gpu.reflection()).await,
    );
    Ok(report)
}

fn record(report: &mut String, name: &str, result: Outcome) {
    match result {
        Ok(detail) => writeln!(report, "ok {name}: {detail}"),
        Err(error) => writeln!(report, "FAIL {name}: {error}"),
    }
    .unwrap();
}
