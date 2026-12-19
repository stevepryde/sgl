# sgl-capture

Zero-dependency offline fixed-rate H.264 MP4 video writer for SGL games.

The game drives its own fixed-step loop, renders offscreen frames, reads back opaque RGBA8 pixels (`sgl_3d::read_output_texture` or `sgl_2d::canvas::Renderer::read_scene`), and streams them to `VideoWriter`. Output cadence follows `VideoConfig::fps`, independent of render time.

## Platform support

- **Native:** `VideoWriter` pipes raw RGBA8 frames into `ffmpeg` (`libx264`, `+faststart`). Requires `ffmpeg` on `PATH` (missing binary returns `VideoError::EncoderNotFound`).
- **Browser (`wasm32`):** `VideoWriter` is native-only; `VideoConfig`, `VideoQuality`, and `VideoError` still compile. Read frames asynchronously with `sgl_3d::read_output_texture_async` or `sgl_2d::canvas::Renderer::read_scene_async`.

## Usage & soundtrack

```rust,ignore
use sgl_capture::{VideoConfig, VideoQuality, VideoWriter};

let config = VideoConfig { quality: VideoQuality::High, ..VideoConfig::new(1920, 1080, 60, "out.mp4") };
let mut writer = VideoWriter::open(config)?; // or VideoWriter::open_with_audio(config, "soundtrack.wav")?
writer.write_frame(&rgba8_bytes)?;
writer.finish()?;
```

- **Audio muxing:** `VideoWriter::open_with_audio(config, wav_path)` encodes AAC from frame 0 in the same FFmpeg process (padding short audio with silence, trimming excess, keeping `+faststart`, no temp files). Keep the WAV file readable until `finish()`. Empty/missing/directory paths return `VideoError::InvalidConfig`; malformed WAV data fails in `write_frame` or `finish`. Dropping before `finish()` may leave an incomplete file.
- **Validation limits:** `width` and `height` must be even and `>= 2`; `fps` must be in `1..=1000`.

## Quality tiers (`VideoQuality`)

| Tier | Output | Intended use |
| --- | --- | --- |
| `Low` | Compact `yuv420p` | Fast previews |
| `Standard` *(default)* | Balanced `yuv420p` | Trailers and QA |
| `High` | High-fidelity `yuv420p` | Showcase renders |
| `Lossless` | Lossless `yuv444p` H.264 | Pixel inspection |

See [`examples/sgl-3d/examples/video_capture.rs`](../../examples/sgl-3d/examples/video_capture.rs) for a complete offline capture loop (`sgl-core::replay` + `sgl-3d` + `sgl-2d` + `sgl-capture`).
