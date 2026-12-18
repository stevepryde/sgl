# sgl-capture

Offline fixed-rate video writer for SGL games with zero Rust dependencies.

A game owns its simulation loop, renders frames offscreen at a fixed step,
reads back opaque RGBA8 pixels (`sgl_3d::read_output_texture` or
`sgl_2d::canvas::Renderer::read_scene`), and writes them into [`VideoWriter`]
one frame at a time. Output timing follows the configured `fps`, independent
of how long each frame took to render.

## Native vs browser (`D-48`)

- **Native:** [`VideoWriter`] encodes H.264 MP4 (`libx264`, `+faststart`) by
  streaming raw RGBA8 frames into `ffmpeg` over a pipe. `ffmpeg` must be
  available on `PATH`; missing binaries return `VideoError::EncoderNotFound`.
- **Browser (`wasm32`):** file-writing `VideoWriter` is native-only (like
  `sgl_2d::canvas::Renderer::capture_scene` and
  `sgl_3d::capture_output_texture`). Browser builds still compile
  `VideoConfig`, `VideoQuality`, and `VideoError`, and read frames back
  asynchronously with `sgl_3d::read_output_texture_async` or
  `sgl_2d::canvas::Renderer::read_scene_async`.

## Soundtrack

For a native MP4 with audio, use
`VideoWriter::open_with_audio(config, "soundtrack.wav")?` in place of
`VideoWriter::open(config)?`. Keep the complete WAV available through
`finish()`. The same FFmpeg process encodes AAC from frame zero, pads short
audio with silence and trims long audio to the video. The MP4 retains
`+faststart`. No temporary files are needed.

Empty, missing and directory inputs return `VideoError::InvalidConfig`.
FFmpeg reports malformed WAV data through `write_frame` or `finish`.
Dropping the writer stops encoding and can leave an incomplete destination.

## Quality tiers

Games choose a [`VideoQuality`] tier rather than raw codec flags (`S3D-6`):

- `VideoQuality::Low` — compact `yuv420p` preview
- `VideoQuality::Standard` (default) — balanced `yuv420p` for trailers and QA
- `VideoQuality::High` — high-fidelity `yuv420p` for showcase captures
- `VideoQuality::Lossless` — lossless `yuv444p` H.264 for inspection

Dimensions must be even and at least `2×2`; `fps` must be in `1..=1000`.

See [`examples/sgl-3d/examples/video_capture.rs`](../../examples/sgl-3d/examples/video_capture.rs)
for a complete deterministic offline capture loop combining `sgl-core::replay`,
`sgl-3d`, `sgl-2d`, and `sgl-capture`.
