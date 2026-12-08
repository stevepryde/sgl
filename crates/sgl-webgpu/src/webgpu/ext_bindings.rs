// Ported from wgpu v30.0.2, wgpu/src/backend/webgpu/ext_bindings.rs
// (https://github.com/gfx-rs/wgpu, MIT OR Apache-2.0, copyright the gfx-rs
// developers); see PROVENANCE.md.

//! Extension bindings for WebGPU.
//!
//! These contain ideomatic Rust extension traits for various parts of the WebGPU
//! bindings that are missing, need to be improved, or otherwise need to be different
//! from the generated web_sys bindings.

use super::webgpu_sys;
use wasm_bindgen::prelude::*;

use alloc::{string::String, vec::Vec};
use core::cell::{Cell, RefCell};
use js_sys::JsString;
use wgpu::custom as dispatch;

use super::{with_js_slice, AsWeb as _};

/// Extension trait for [`web_sys::Navigator`] and [`web_sys::WorkerNavigator`] to
/// access the `gpu` property.
pub trait NavigatorGpu {
    /// Get the `gpu` property.
    ///
    /// This is intentionally a free function, to prevent overload conflicts with
    /// the method if it is enabled in web-sys itself.
    fn gpu(navigator: &Self) -> webgpu_sys::Gpu;
}

// --- Bindings for `Navigator` ---
#[wasm_bindgen]
extern "C" {
    /// Create a fake class which we tell wasm-bindgen has access to the `gpu` property.
    #[wasm_bindgen]
    type NavigatorWithGpu;

    #[wasm_bindgen(method, getter)]
    fn gpu(ext: &NavigatorWithGpu) -> webgpu_sys::Gpu;
}

// --- Bindings for `GPUPipelineError` ---
// SGL: the vendored bindings (wasm-bindgen 0.2.127) have no `GPUPipelineError`,
// which rejects `createRenderPipelineAsync` and `createComputePipelineAsync`
// (PROVENANCE.md). `reason` is read as a string, not as the generated
// `GPUPipelineErrorReason` enum, whose name wgpu's own bindings would share.
#[wasm_bindgen]
extern "C" {
    /// A `GPUPipelineError`, a `DOMException` with a `reason`.
    #[wasm_bindgen(js_name = GPUPipelineError, extends = js_sys::Object)]
    #[derive(Debug, Clone)]
    pub type GpuPipelineError;

    /// `"validation"` or `"internal"`.
    #[wasm_bindgen(method, getter)]
    pub fn reason(this: &GpuPipelineError) -> String;

    /// The `DOMException`'s message.
    #[wasm_bindgen(method, getter)]
    pub fn message(this: &GpuPipelineError) -> String;
}

impl NavigatorGpu for web_sys::Navigator {
    fn gpu(navigator: &Self) -> webgpu_sys::Gpu {
        // Must be an unchecked ref as this class does not exist at runtime.
        let extension: &NavigatorWithGpu = navigator.unchecked_ref();
        extension.gpu()
    }
}

impl NavigatorGpu for web_sys::WorkerNavigator {
    fn gpu(navigator: &Self) -> webgpu_sys::Gpu {
        // Must be an unchecked ref as this class does not exist at runtime.
        let extension: &NavigatorWithGpu = navigator.unchecked_ref();
        extension.gpu()
    }
}

// --- Per-frame calls without JS garbage ---
// SGL (#1064, PROVENANCE.md): wasm-bindgen's generated glue builds a JS
// object or array for every descriptor, a `Uint8Array` or `Uint32Array`
// view for every slice it hands the browser, and a closure and `arguments`
// object for every `catch` binding, so a frame's passes, buffer writes,
// dynamic-offset binds and submits each left garbage on the JS heap. These
// helpers make one call apiece instead: they fill descriptor objects and
// arrays made once, read slices straight out of the wasm memory's own
// `ArrayBuffer`, and catch exceptions in JS, where a `try` costs nothing.
// The browser converts a descriptor into its own copy before a call
// returns, so each helper clears every handle it stored as the call returns
// and no template keeps a view, query set or command buffer alive.
#[wasm_bindgen(inline_js = r#"
let memory = null;
let offsetView = null;
let lastError;

export function sglUseMemory(m) { memory = m; }

export function sglTakeError() {
  const error = lastError;
  lastError = undefined;
  return error;
}

// `memory.buffer` is the same object until the memory grows, and a fresh
// one after, so the bytes passed are never a detached buffer's.
export function sglWriteBuffer(queue, buffer, offset, start, size) {
  try {
    queue.writeBuffer(buffer, offset, memory.buffer, start, size);
    return true;
  } catch (error) {
    lastError = error;
    return false;
  }
}

export function sglSetBindGroup(encoder, index, group, start, length) {
  const buffer = memory.buffer;
  if (offsetView === null || offsetView.buffer !== buffer) offsetView = new Uint32Array(buffer);
  try {
    encoder.setBindGroup(index, group ?? null, offsetView, start, length);
    return true;
  } catch (error) {
    lastError = error;
    return false;
  }
}

const MAX_SLOTS = 8;
const lists = (fill) => Array.from({ length: MAX_SLOTS + 1 }, (_, n) => new Array(n).fill(fill));

const colors = Array.from({ length: MAX_SLOTS }, () => ({
  view: undefined, resolveTarget: undefined, depthSlice: undefined,
  loadOp: "load", storeOp: "store", clearValue: undefined,
}));
const clearValues = Array.from({ length: MAX_SLOTS }, () => ({ r: 0, g: 0, b: 0, a: 0 }));
const colorLists = lists(null);
const depthStencil = {
  view: undefined,
  depthClearValue: undefined, depthLoadOp: undefined, depthStoreOp: undefined, depthReadOnly: false,
  stencilClearValue: undefined, stencilLoadOp: undefined, stencilStoreOp: undefined, stencilReadOnly: false,
};
const renderTimestamps = { querySet: undefined, beginningOfPassWriteIndex: undefined, endOfPassWriteIndex: undefined };
const renderPass = {
  label: undefined, colorAttachments: colorLists[0], depthStencilAttachment: undefined,
  occlusionQuerySet: undefined, timestampWrites: undefined,
};

export function sglColorAttachment(slot, view, resolveTarget, depthSlice, clear, discard, r, g, b, a) {
  const attachment = colors[slot];
  attachment.view = view;
  attachment.resolveTarget = resolveTarget ?? undefined;
  attachment.depthSlice = depthSlice ?? undefined;
  attachment.loadOp = clear ? "clear" : "load";
  attachment.storeOp = discard ? "discard" : "store";
  if (clear) {
    const value = clearValues[slot];
    value.r = r; value.g = g; value.b = b; value.a = a;
    attachment.clearValue = value;
  } else {
    attachment.clearValue = undefined;
  }
}

// `depthLoad` and `stencilLoad`: 0 for no ops (read-only), 1 load, 2 clear.
export function sglBeginRenderPass(
  encoder, count, present, view, depthLoad, depthClear, depthDiscard,
  stencilLoad, stencilClear, stencilDiscard, occlusionQuerySet, querySet, beginning, end, label,
) {
  const list = colorLists[count];
  for (let slot = 0; slot < count; slot++) list[slot] = (present >>> slot) & 1 ? colors[slot] : null;
  renderPass.colorAttachments = list;
  renderPass.label = label ?? undefined;
  if (view) {
    depthStencil.view = view;
    depthStencil.depthReadOnly = depthLoad === 0;
    depthStencil.depthLoadOp = depthLoad === 0 ? undefined : depthLoad === 2 ? "clear" : "load";
    depthStencil.depthClearValue = depthLoad === 2 ? depthClear : undefined;
    depthStencil.depthStoreOp = depthLoad === 0 ? undefined : depthDiscard ? "discard" : "store";
    depthStencil.stencilReadOnly = stencilLoad === 0;
    depthStencil.stencilLoadOp = stencilLoad === 0 ? undefined : stencilLoad === 2 ? "clear" : "load";
    depthStencil.stencilClearValue = stencilLoad === 2 ? stencilClear : undefined;
    depthStencil.stencilStoreOp = stencilLoad === 0 ? undefined : stencilDiscard ? "discard" : "store";
    renderPass.depthStencilAttachment = depthStencil;
  } else {
    renderPass.depthStencilAttachment = undefined;
  }
  renderPass.occlusionQuerySet = occlusionQuerySet ?? undefined;
  if (querySet) {
    renderTimestamps.querySet = querySet;
    renderTimestamps.beginningOfPassWriteIndex = beginning ?? undefined;
    renderTimestamps.endOfPassWriteIndex = end ?? undefined;
    renderPass.timestampWrites = renderTimestamps;
  } else {
    renderPass.timestampWrites = undefined;
  }
  try {
    return encoder.beginRenderPass(renderPass);
  } catch (error) {
    lastError = error;
    return undefined;
  } finally {
    for (let slot = 0; slot < count; slot++) {
      colors[slot].view = undefined;
      colors[slot].resolveTarget = undefined;
      list[slot] = null;
    }
    depthStencil.view = undefined;
    renderTimestamps.querySet = undefined;
    renderPass.depthStencilAttachment = undefined;
    renderPass.occlusionQuerySet = undefined;
    renderPass.timestampWrites = undefined;
    renderPass.label = undefined;
  }
}

const computeTimestamps = { querySet: undefined, beginningOfPassWriteIndex: undefined, endOfPassWriteIndex: undefined };
const computePass = { label: undefined, timestampWrites: undefined };

export function sglBeginComputePass(encoder, label, querySet, beginning, end) {
  computePass.label = label ?? undefined;
  if (querySet) {
    computeTimestamps.querySet = querySet;
    computeTimestamps.beginningOfPassWriteIndex = beginning ?? undefined;
    computeTimestamps.endOfPassWriteIndex = end ?? undefined;
    computePass.timestampWrites = computeTimestamps;
  } else {
    computePass.timestampWrites = undefined;
  }
  try {
    return encoder.beginComputePass(computePass);
  } finally {
    computeTimestamps.querySet = undefined;
    computePass.timestampWrites = undefined;
    computePass.label = undefined;
  }
}

const labelled = { label: undefined };

export function sglCreateCommandEncoder(device, label) {
  labelled.label = label;
  try {
    return device.createCommandEncoder(labelled);
  } finally {
    labelled.label = undefined;
  }
}

export function sglFinish(encoder, label) {
  labelled.label = label;
  try {
    return encoder.finish(labelled);
  } finally {
    labelled.label = undefined;
  }
}

const submitLists = lists(null);

export function sglSubmit(queue, count, b0, b1, b2, b3, b4, b5, b6, b7) {
  const list = submitLists[count];
  switch (count) {
    case 8: list[7] = b7; // falls through
    case 7: list[6] = b6; // falls through
    case 6: list[5] = b5; // falls through
    case 5: list[4] = b4; // falls through
    case 4: list[3] = b3; // falls through
    case 3: list[2] = b2; // falls through
    case 2: list[1] = b1; // falls through
    case 1: list[0] = b0;
  }
  try {
    queue.submit(list);
  } finally {
    list.fill(null);
  }
}
"#)]
extern "C" {
    #[wasm_bindgen(js_name = sglUseMemory)]
    fn use_memory(memory: &JsValue);

    #[wasm_bindgen(js_name = sglTakeError)]
    fn take_error() -> JsValue;

    #[wasm_bindgen(js_name = sglWriteBuffer)]
    fn write_buffer_js(
        queue: &webgpu_sys::GpuQueue,
        buffer: &webgpu_sys::GpuBuffer,
        offset: f64,
        start: u32,
        size: u32,
    ) -> bool;

    #[wasm_bindgen(js_name = sglSetBindGroup)]
    fn set_bind_group_js(
        encoder: &JsValue,
        index: u32,
        group: Option<&webgpu_sys::GpuBindGroup>,
        start: u32,
        length: u32,
    ) -> bool;

    #[wasm_bindgen(js_name = sglColorAttachment)]
    fn color_attachment_js(
        slot: u32,
        view: &webgpu_sys::GpuTextureView,
        resolve_target: Option<&webgpu_sys::GpuTextureView>,
        depth_slice: Option<u32>,
        clear: bool,
        discard: bool,
        r: f64,
        g: f64,
        b: f64,
        a: f64,
    );

    #[wasm_bindgen(js_name = sglBeginRenderPass)]
    fn begin_render_pass_js(
        encoder: &webgpu_sys::GpuCommandEncoder,
        count: u32,
        present: u32,
        view: Option<&webgpu_sys::GpuTextureView>,
        depth_load: u32,
        depth_clear: f32,
        depth_discard: bool,
        stencil_load: u32,
        stencil_clear: u32,
        stencil_discard: bool,
        occlusion_query_set: Option<&webgpu_sys::GpuQuerySet>,
        query_set: Option<&webgpu_sys::GpuQuerySet>,
        beginning: Option<u32>,
        end: Option<u32>,
        label: Option<&JsString>,
    ) -> Option<webgpu_sys::GpuRenderPassEncoder>;

    #[wasm_bindgen(js_name = sglBeginComputePass)]
    fn begin_compute_pass_js(
        encoder: &webgpu_sys::GpuCommandEncoder,
        label: Option<&JsString>,
        query_set: Option<&webgpu_sys::GpuQuerySet>,
        beginning: Option<u32>,
        end: Option<u32>,
    ) -> webgpu_sys::GpuComputePassEncoder;

    #[wasm_bindgen(js_name = sglCreateCommandEncoder)]
    fn create_command_encoder_js(
        device: &webgpu_sys::GpuDevice,
        label: &JsString,
    ) -> webgpu_sys::GpuCommandEncoder;

    #[wasm_bindgen(js_name = sglFinish)]
    fn finish_js(
        encoder: &webgpu_sys::GpuCommandEncoder,
        label: &JsString,
    ) -> webgpu_sys::GpuCommandBuffer;

    #[wasm_bindgen(js_name = sglSubmit)]
    fn submit_js(
        queue: &webgpu_sys::GpuQueue,
        count: u32,
        b0: Option<&webgpu_sys::GpuCommandBuffer>,
        b1: Option<&webgpu_sys::GpuCommandBuffer>,
        b2: Option<&webgpu_sys::GpuCommandBuffer>,
        b3: Option<&webgpu_sys::GpuCommandBuffer>,
        b4: Option<&webgpu_sys::GpuCommandBuffer>,
        b5: Option<&webgpu_sys::GpuCommandBuffer>,
        b6: Option<&webgpu_sys::GpuCommandBuffer>,
        b7: Option<&webgpu_sys::GpuCommandBuffer>,
    );
}

/// The most colour attachments or command buffers the templates hold, which
/// is WebGPU's limit on colour attachments.
const MAX_SLOTS: usize = 8;

thread_local! {
    /// Whether this thread's helper module has the wasm memory.
    static MEMORY_SHARED: Cell<bool> = const { Cell::new(false) };
}

/// Hands the helper module the wasm memory, once a thread.
fn share_memory() {
    MEMORY_SHARED.with(|shared| {
        if !shared.get() {
            use_memory(&wasm_bindgen::memory());
            shared.set(true);
        }
    });
}

/// `GPUQueue.writeBuffer` of `data`, read in place from the wasm memory.
pub(super) fn write_buffer(
    queue: &webgpu_sys::GpuQueue,
    buffer: &webgpu_sys::GpuBuffer,
    offset: wgpu::BufferAddress,
    data: &[u8],
) {
    share_memory();
    if !write_buffer_js(
        queue,
        buffer,
        offset as f64,
        data.as_ptr() as u32,
        data.len() as u32,
    ) {
        panic!("sgl-webgpu: writeBuffer failed: {:?}", take_error());
    }
}

/// `setBindGroup` with dynamic offsets, read in place from the wasm memory,
/// on a render pass, compute pass or render bundle encoder.
pub(super) fn set_bind_group(
    encoder: &JsValue,
    index: u32,
    group: Option<&webgpu_sys::GpuBindGroup>,
    offsets: &[wgpu::DynamicOffset],
) {
    share_memory();
    // `u32`s are 4-aligned, so the element index is exact.
    let start = offsets.as_ptr() as u32 / 4;
    if !set_bind_group_js(encoder, index, group, start, offsets.len() as u32) {
        panic!("sgl-webgpu: setBindGroup failed: {:?}", take_error());
    }
}

/// `beginRenderPass`, or `None` for more colour attachments than the
/// templates hold, which the caller maps as upstream does for the browser
/// to reject.
pub(super) fn begin_render_pass(
    encoder: &webgpu_sys::GpuCommandEncoder,
    desc: &wgpu::RenderPassDescriptor<'_>,
) -> Option<webgpu_sys::GpuRenderPassEncoder> {
    if desc.color_attachments.len() > MAX_SLOTS {
        return None;
    }
    let mut present = 0;
    for (slot, attachment) in desc.color_attachments.iter().enumerate() {
        let Some(attachment) = attachment else {
            continue;
        };
        present |= 1 << slot;
        let clear = match attachment.ops.load {
            wgpu::LoadOp::Clear(color) => Some(color),
            // WebGPU can't safely have a ClearOp::DontCare, so we clear to
            // black, as upstream does.
            wgpu::LoadOp::DontCare(_token) => Some(wgpu::Color::BLACK),
            wgpu::LoadOp::Load => None,
        };
        let color = clear.unwrap_or(wgpu::Color::TRANSPARENT);
        color_attachment_js(
            slot as u32,
            &attachment.view.as_web().inner,
            attachment
                .resolve_target
                .map(|target| &target.as_web().inner),
            attachment.depth_slice,
            clear.is_some(),
            attachment.ops.store == wgpu::StoreOp::Discard,
            color.r,
            color.g,
            color.b,
            color.a,
        );
    }

    let depth_stencil = desc.depth_stencil_attachment.as_ref();
    // 0 for no ops, 1 load, 2 clear, with the clear value; a don't-care
    // load clears to 1.0 and 0, as upstream does.
    let (depth_load, depth_clear, depth_discard) =
        match depth_stencil.and_then(|dsa| dsa.depth_ops.as_ref()) {
            None => (0, 0.0, false),
            Some(ops) => {
                let discard = ops.store == wgpu::StoreOp::Discard;
                match ops.load {
                    wgpu::LoadOp::Clear(value) => (2, value, discard),
                    wgpu::LoadOp::DontCare(_token) => (2, 1.0, discard),
                    wgpu::LoadOp::Load => (1, 0.0, discard),
                }
            }
        };
    let (stencil_load, stencil_clear, stencil_discard) =
        match depth_stencil.and_then(|dsa| dsa.stencil_ops.as_ref()) {
            None => (0, 0, false),
            Some(ops) => {
                let discard = ops.store == wgpu::StoreOp::Discard;
                match ops.load {
                    wgpu::LoadOp::Clear(value) => (2, value, discard),
                    wgpu::LoadOp::DontCare(_token) => (2, 0, discard),
                    wgpu::LoadOp::Load => (1, 0, discard),
                }
            }
        };
    let timestamps = desc.timestamp_writes.as_ref();

    let begin = |label: Option<&JsString>| {
        begin_render_pass_js(
            encoder,
            desc.color_attachments.len() as u32,
            present,
            depth_stencil.map(|dsa| &dsa.view.as_web().inner),
            depth_load,
            depth_clear,
            depth_discard,
            stencil_load,
            stencil_clear,
            stencil_discard,
            desc.occlusion_query_set
                .map(|query_set| &query_set.as_web().inner),
            timestamps.map(|writes| &writes.query_set.as_web().inner),
            timestamps.and_then(|writes| writes.beginning_of_pass_write_index),
            timestamps.and_then(|writes| writes.end_of_pass_write_index),
            label,
        )
    };
    let pass = match desc.label {
        None => begin(None),
        Some(label) => with_label(label, |label| begin(Some(label))),
    };
    Some(pass.unwrap_or_else(|| panic!("sgl-webgpu: beginRenderPass failed: {:?}", take_error())))
}

/// `beginComputePass`, with no descriptor when it would be empty.
pub(super) fn begin_compute_pass(
    encoder: &webgpu_sys::GpuCommandEncoder,
    desc: &wgpu::ComputePassDescriptor<'_>,
) -> webgpu_sys::GpuComputePassEncoder {
    let timestamps = desc.timestamp_writes.as_ref();
    if desc.label.is_none() && timestamps.is_none() {
        return encoder.begin_compute_pass();
    }
    let begin = |label: Option<&JsString>| {
        begin_compute_pass_js(
            encoder,
            label,
            timestamps.map(|writes| &writes.query_set.as_web().inner),
            timestamps.and_then(|writes| writes.beginning_of_pass_write_index),
            timestamps.and_then(|writes| writes.end_of_pass_write_index),
        )
    };
    match desc.label {
        None => begin(None),
        Some(label) => with_label(label, |label| begin(Some(label))),
    }
}

/// `createCommandEncoder`, and the label as a JS string for `finish`.
pub(super) fn create_command_encoder(
    device: &webgpu_sys::GpuDevice,
    label: Option<&str>,
) -> (webgpu_sys::GpuCommandEncoder, Option<JsString>) {
    match label {
        None => (device.create_command_encoder(), None),
        Some(label) => with_label(label, |label| {
            (
                create_command_encoder_js(device, label),
                Some(label.clone()),
            )
        }),
    }
}

/// `finish`, labelling the command buffer as its encoder was.
pub(super) fn finish(
    encoder: &webgpu_sys::GpuCommandEncoder,
    label: Option<&JsString>,
) -> webgpu_sys::GpuCommandBuffer {
    match label {
        None => encoder.finish(),
        Some(label) => finish_js(encoder, label),
    }
}

/// `GPUQueue.submit` through a reused array; more command buffers than it
/// holds gather on the stack (`with_js_slice`).
pub(super) fn submit(
    queue: &webgpu_sys::GpuQueue,
    command_buffers: &mut dyn Iterator<Item = dispatch::DispatchCommandBuffer>,
) {
    let mut held: [Option<dispatch::DispatchCommandBuffer>; MAX_SLOTS] = Default::default();
    let mut count = 0;
    while let Some(buffer) = command_buffers.next() {
        if count == MAX_SLOTS {
            let buffers = held
                .into_iter()
                .flatten()
                .chain(core::iter::once(buffer))
                .chain(command_buffers)
                .map(|buffer| buffer.as_web().inner.clone());
            with_js_slice::<_, _, 16>(buffers, |buffers| queue.submit(buffers));
            return;
        }
        held[count] = Some(buffer);
        count += 1;
    }
    let slot = |index: usize| held[index].as_ref().map(|buffer| &buffer.as_web().inner);
    submit_js(
        queue,
        count as u32,
        slot(0),
        slot(1),
        slot(2),
        slot(3),
        slot(4),
        slot(5),
        slot(6),
        slot(7),
    );
}

// --- Labels ---
// SGL (#1064): a label crosses into JS as a string `TextDecoder` builds on
// every call. Passes take the same few labels every frame, so each thread
// keeps the JS strings of the last `LABEL_ENTRIES` labels it was given,
// matched by their text, not by address: a label formatted on the stack can
// reuse a freed label's address.

/// How many labels a thread keeps; past it the oldest is replaced.
const LABEL_ENTRIES: usize = 128;

struct LabelEntry {
    hash: u64,
    text: String,
    js: JsString,
}

#[derive(Default)]
struct Labels {
    entries: Vec<LabelEntry>,
    /// The entry the next new label replaces once the table is full.
    next: usize,
}

thread_local! {
    static LABELS: RefCell<Labels> = RefCell::default();
}

/// FNV-1a, to skip most entries without comparing their text.
fn label_hash(label: &str) -> u64 {
    label.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

impl Labels {
    fn find_or_insert(&mut self, label: &str) -> usize {
        let hash = label_hash(label);
        if let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.hash == hash && entry.text == label)
        {
            return index;
        }
        if self.entries.len() < LABEL_ENTRIES {
            if self.entries.capacity() == 0 {
                self.entries.reserve_exact(LABEL_ENTRIES);
            }
            self.entries.push(LabelEntry {
                hash,
                text: String::from(label),
                js: JsString::from(label),
            });
            return self.entries.len() - 1;
        }
        let index = self.next;
        self.next = (index + 1) % LABEL_ENTRIES;
        let entry = &mut self.entries[index];
        entry.hash = hash;
        entry.text.clear();
        entry.text.push_str(label);
        entry.js = JsString::from(label);
        index
    }
}

/// Calls `use_label` with `label` as a JS string.
fn with_label<R>(label: &str, use_label: impl FnOnce(&JsString) -> R) -> R {
    LABELS.with(|labels| {
        let index = labels.borrow_mut().find_or_insert(label);
        use_label(&labels.borrow().entries[index].js)
    })
}
