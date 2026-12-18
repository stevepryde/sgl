//! Offline fixed-rate video writer for SGL games.
//!
//! `sgl-capture` has zero external Rust dependencies and knows nothing of
//! `wgpu`, `sgl-3d`, or `sgl-2d`. A game reads RGBA8 frames back from its
//! renderer (for example via `sgl_3d::read_output_texture` or
//! `sgl_2d::canvas::Renderer::read_scene`) and streams them into
//! [`VideoWriter`] at a fixed frame rate, independent of wall-clock render
//! speed.
//!
//! On native targets, [`VideoWriter`] invokes `ffmpeg` (`libx264`, MP4 with
//! `+faststart`) over a pipe. On `wasm32`, only the shared configuration and
//! error types are compiled; browser games capture frames asynchronously via
//! `sgl_3d::read_output_texture_async` or `sgl_2d::canvas::Renderer::read_scene_async`.

use std::fmt;
use std::path::PathBuf;

/// Maximum supported fixed frame rate in frames per second.
pub const MAX_FPS: u32 = 1000;

/// Visual quality tier for offline H.264 video output.
///
/// Games select a quality tier rather than raw encoder flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VideoQuality {
    /// Smaller file size for quick previews (`yuv420p`, higher compression).
    Low,
    /// Balanced size and fidelity for trailers and review captures (`yuv420p`).
    #[default]
    Standard,
    /// High fidelity for showcase captures (`yuv420p`, low quantization).
    High,
    /// Mathematically lossless YUV 4:4:4 H.264 for pixel-level inspection.
    Lossless,
}

#[cfg(not(target_arch = "wasm32"))]
impl VideoQuality {
    fn ffmpeg_args(self) -> [&'static str; 6] {
        match self {
            Self::Low => ["-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "28"],
            Self::Standard => ["-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "20"],
            Self::High => ["-pix_fmt", "yuv420p", "-preset", "medium", "-crf", "14"],
            Self::Lossless => ["-pix_fmt", "yuv444p", "-preset", "ultrafast", "-crf", "0"],
        }
    }
}

/// Configuration for an offline fixed-rate video capture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoConfig {
    /// Output frame width in pixels (even, at least 2).
    pub width: u32,
    /// Output frame height in pixels (even, at least 2).
    pub height: u32,
    /// Fixed playback frame rate in frames per second (`1..=1000`).
    pub fps: u32,
    /// Output quality tier.
    pub quality: VideoQuality,
    /// Destination video file path (typically `.mp4`).
    pub path: PathBuf,
}

impl VideoConfig {
    /// Creates a configuration with [`VideoQuality::Standard`].
    #[must_use]
    pub fn new(width: u32, height: u32, fps: u32, path: impl Into<PathBuf>) -> Self {
        Self {
            width,
            height,
            fps,
            quality: VideoQuality::Standard,
            path: path.into(),
        }
    }

    /// Validates dimensions, frame rate, and path, returning the exact byte
    /// size required for each tightly packed RGBA8 input frame.
    pub fn expected_frame_bytes(&self) -> Result<usize, VideoError> {
        if self.width < 2 || self.height < 2 {
            return Err(VideoError::InvalidConfig(format!(
                "video dimensions must be at least 2x2, got {}x{}",
                self.width, self.height
            )));
        }
        if !self.width.is_multiple_of(2) || !self.height.is_multiple_of(2) {
            return Err(VideoError::InvalidConfig(format!(
                "video dimensions must be even for YUV 4:2:0 compatibility, got {}x{}",
                self.width, self.height
            )));
        }
        if self.fps == 0 || self.fps > MAX_FPS {
            return Err(VideoError::InvalidConfig(format!(
                "video fps must be in 1..={MAX_FPS}, got {}",
                self.fps
            )));
        }
        if self.path.as_os_str().is_empty() {
            return Err(VideoError::InvalidConfig(
                "video output path must not be empty".to_owned(),
            ));
        }
        let bytes_u64 = u64::from(self.width)
            .checked_mul(u64::from(self.height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| {
                VideoError::InvalidConfig("video frame byte size overflowed".to_owned())
            })?;
        usize::try_from(bytes_u64).map_err(|_| {
            VideoError::InvalidConfig("video frame byte size exceeds platform usize".to_owned())
        })
    }
}

/// Typed failure returned by [`VideoConfig`] validation and [`VideoWriter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VideoError {
    /// The external `ffmpeg` encoder binary was not found or failed its version probe.
    EncoderNotFound(String),
    /// The requested [`VideoConfig`] parameters are invalid.
    InvalidConfig(String),
    /// A submitted frame buffer did not match `width * height * 4` bytes.
    FrameSizeMismatch { expected: usize, actual: usize },
    /// The encoder process rejected input or exited with an error.
    EncodeFailed(String),
    /// A filesystem or process I/O error occurred.
    Io(String),
}

impl fmt::Display for VideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EncoderNotFound(message) => write!(f, "video encoder not found: {message}"),
            Self::InvalidConfig(message) => write!(f, "invalid video configuration: {message}"),
            Self::FrameSizeMismatch { expected, actual } => write!(
                f,
                "video frame byte size mismatch: expected {expected} bytes, got {actual}"
            ),
            Self::EncodeFailed(message) => write!(f, "video encoding failed: {message}"),
            Self::Io(message) => write!(f, "video I/O error: {message}"),
        }
    }
}

impl std::error::Error for VideoError {}

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::{VideoConfig, VideoError};
    use std::borrow::Cow;
    use std::ffi::OsStr;
    use std::io::{ErrorKind, Read, Write};
    use std::path::Path;
    use std::process::{Child, ChildStderr, ChildStdin, Command, Stdio};
    use std::thread::JoinHandle;

    /// Maximum `stderr` diagnostic bytes retained from an encoder subprocess.
    /// Any additional output is drained and discarded so the child never blocks
    /// on a full OS pipe buffer while `write_frame` writes to `stdin`.
    const MAX_STDERR_BYTES: usize = 64 * 1024;

    /// Prefixes relative paths beginning with `'-'` or containing `':'` before
    /// any path separator with `./` so `ffmpeg` (which has no `--` option
    /// terminator) never treats a filename as a CLI flag, `stdout` (`"-"`), or
    /// a protocol URL (`"file:..."`, `"http:..."`).
    pub(crate) fn ffmpeg_path(path: &Path) -> Cow<'_, Path> {
        let bytes = path.as_os_str().as_encoded_bytes();
        let needs_prefix = path.is_relative()
            && (bytes.starts_with(b"-")
                || bytes
                    .iter()
                    .take_while(|&&b| b != b'/' && b != b'\\')
                    .any(|&b| b == b':'));
        if needs_prefix {
            Cow::Owned(Path::new(".").join(path))
        } else {
            Cow::Borrowed(path)
        }
    }

    fn same_file(a: &Path, b: &Path) -> bool {
        if a == b {
            return true;
        }
        if a.canonicalize()
            .is_ok_and(|ca| b.canonicalize().is_ok_and(|cb| ca == cb))
        {
            return true;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if let (Ok(ma), Ok(mb)) = (std::fs::metadata(a), std::fs::metadata(b)) {
                return ma.dev() == mb.dev() && ma.ino() == mb.ino();
            }
        }
        false
    }

    /// Streams tightly packed RGBA8 frames into an offline fixed-rate MP4 file
    /// via `ffmpeg`.
    ///
    /// Dropping a [`VideoWriter`] without calling [`finish`](Self::finish)
    /// terminates and reaps the child encoder process so no orphan remains.
    pub struct VideoWriter {
        config: VideoConfig,
        expected_frame_bytes: usize,
        frames_written: u64,
        child: Option<Child>,
        stdin: Option<ChildStdin>,
        stderr_reader: Option<JoinHandle<String>>,
    }

    impl VideoWriter {
        /// Probes `ffmpeg` on `PATH` and opens a new video file for writing.
        pub fn open(config: VideoConfig) -> Result<Self, VideoError> {
            Self::open_with_program(config, OsStr::new("ffmpeg"), None)
        }

        /// Encode a WAV soundtrack alongside the video in the same process.
        /// Supply a complete local file and keep it available until [`Self::finish`].
        /// AAC starts at frame zero, padded with silence or trimmed to the video.
        /// No temporary files are created.
        pub fn open_with_audio(
            config: VideoConfig,
            wav: impl AsRef<Path>,
        ) -> Result<Self, VideoError> {
            Self::open_with_program(config, OsStr::new("ffmpeg"), Some(wav.as_ref()))
        }

        pub(crate) fn open_with_program(
            config: VideoConfig,
            program: &OsStr,
            wav: Option<&Path>,
        ) -> Result<Self, VideoError> {
            let expected_frame_bytes = config.expected_frame_bytes()?;
            if let Some(path) = wav {
                if path.as_os_str().is_empty() || !path.is_file() {
                    return Err(VideoError::InvalidConfig(format!(
                        "audio input must name an existing WAV file, got '{}'",
                        path.display()
                    )));
                }
                if same_file(&config.path, path) {
                    return Err(VideoError::InvalidConfig(
                        "audio input and video output must be different files".to_owned(),
                    ));
                }
            }

            match Command::new(program)
                .arg("-version")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
            {
                Ok(status) if status.success() => {}
                Ok(status) => {
                    return Err(VideoError::EncoderNotFound(format!(
                        "{} exited with status {status}",
                        program.display()
                    )));
                }
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    return Err(VideoError::EncoderNotFound(format!(
                        "{} was not found on PATH (install ffmpeg to record video)",
                        program.display()
                    )));
                }
                Err(error) => {
                    return Err(VideoError::Io(format!(
                        "failed to probe {}: {error}",
                        program.display()
                    )));
                }
            }

            if let Some(parent) = config
                .path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent).map_err(|error| {
                    VideoError::Io(format!(
                        "failed to create output directory {}: {error}",
                        parent.display()
                    ))
                })?;
            }

            let mut command = encoder_command(program, &config, wav);
            let mut child = command.spawn().map_err(|error| {
                if error.kind() == ErrorKind::NotFound {
                    VideoError::EncoderNotFound(format!("{} was not found", program.display()))
                } else {
                    VideoError::Io(format!("failed to spawn {}: {error}", program.display()))
                }
            })?;

            let stdin = child.stdin.take();
            let stderr_reader = spawn_stderr_drain(child.stderr.take());

            Ok(Self {
                config,
                expected_frame_bytes,
                frames_written: 0,
                child: Some(child),
                stdin,
                stderr_reader,
            })
        }

        /// Returns the configuration this writer was opened with.
        #[must_use]
        pub fn config(&self) -> &VideoConfig {
            &self.config
        }

        /// Returns the number of frames written so far.
        #[must_use]
        pub fn frames_written(&self) -> u64 {
            self.frames_written
        }

        /// Appends one tightly packed RGBA8 frame (`width * height * 4` bytes).
        pub fn write_frame(&mut self, rgba8: &[u8]) -> Result<(), VideoError> {
            if rgba8.len() != self.expected_frame_bytes {
                return Err(VideoError::FrameSizeMismatch {
                    expected: self.expected_frame_bytes,
                    actual: rgba8.len(),
                });
            }
            let Some(stdin) = self.stdin.as_mut() else {
                return Err(VideoError::EncodeFailed(
                    "video writer encoder pipe is closed".to_owned(),
                ));
            };
            if let Err(io_error) = stdin.write_all(rgba8) {
                self.stdin = None;
                let detail = self.wait_and_collect_error(&io_error.to_string());
                return Err(VideoError::EncodeFailed(detail));
            }
            self.frames_written += 1;
            Ok(())
        }

        /// Closes the encoder pipe, waits for `ffmpeg` to finalize the output
        /// file, and returns the total number of frames written.
        pub fn finish(mut self) -> Result<u64, VideoError> {
            self.stdin = None;
            let Some(mut child) = self.child.take() else {
                return Err(VideoError::EncodeFailed(
                    "video encoder process already exited".to_owned(),
                ));
            };
            let status = child
                .wait()
                .map_err(|error| VideoError::Io(format!("failed waiting on ffmpeg: {error}")))?;
            let stderr_text = join_stderr(self.stderr_reader.take());
            if self.frames_written == 0 {
                return Err(VideoError::EncodeFailed(if stderr_text.is_empty() {
                    "no frames were written".to_owned()
                } else {
                    stderr_text
                }));
            }
            if !status.success() {
                let message = if stderr_text.is_empty() {
                    format!("ffmpeg exited with status {status}")
                } else {
                    stderr_text
                };
                return Err(VideoError::EncodeFailed(message));
            }
            Ok(self.frames_written)
        }

        fn wait_and_collect_error(&mut self, fallback: &str) -> String {
            self.stdin = None;
            let status_note = self.child.take().and_then(|mut child| {
                child
                    .wait()
                    .ok()
                    .map(|status| format!("ffmpeg exited with status {status}"))
            });
            let stderr_text = join_stderr(self.stderr_reader.take());
            if !stderr_text.is_empty() {
                stderr_text
            } else if let Some(note) = status_note {
                format!("{fallback} ({note})")
            } else {
                fallback.to_owned()
            }
        }
    }

    impl Drop for VideoWriter {
        fn drop(&mut self) {
            self.stdin = None;
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            let _ = join_stderr(self.stderr_reader.take());
        }
    }

    fn encoder_command(program: &OsStr, config: &VideoConfig, wav: Option<&Path>) -> Command {
        let video_size = format!("{}x{}", config.width, config.height);
        let fps = config.fps.to_string();
        let quality_args = config.quality.ffmpeg_args();
        let output_arg = ffmpeg_path(&config.path);

        let mut command = Command::new(program);
        command.args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &video_size,
            "-framerate",
            &fps,
            "-i",
            "pipe:0",
        ]);
        if let Some(path) = wav {
            command
                .arg("-xerror")
                .args(["-f", "wav", "-i"])
                .arg(ffmpeg_path(path).as_os_str())
                .args([
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:a",
                    "aac",
                    "-af",
                    "apad",
                    "-shortest",
                ]);
        } else {
            command.arg("-an");
        }
        command
            .args(["-c:v", "libx264"])
            .args(quality_args)
            .args(["-movflags", "+faststart"])
            .arg(output_arg.as_os_str())
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        command
    }

    fn spawn_stderr_drain(stderr: Option<ChildStderr>) -> Option<JoinHandle<String>> {
        let mut stderr = stderr?;
        Some(std::thread::spawn(move || {
            let mut retained = Vec::new();
            let mut chunk = [0u8; 4096];
            let mut truncated = false;
            loop {
                match stderr.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        let remaining = MAX_STDERR_BYTES.saturating_sub(retained.len());
                        if remaining > 0 {
                            let take = n.min(remaining);
                            retained.extend_from_slice(&chunk[..take]);
                            if take < n {
                                truncated = true;
                            }
                        } else {
                            truncated = true;
                        }
                    }
                    Err(error) if error.kind() == ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            let mut text = String::from_utf8_lossy(&retained).trim().to_owned();
            if truncated {
                text.push_str(" ... [stderr truncated]");
            }
            text
        }))
    }

    fn join_stderr(handle: Option<JoinHandle<String>>) -> String {
        handle
            .and_then(|handle| handle.join().ok())
            .unwrap_or_default()
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use native::VideoWriter;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod audio_tests;

#[cfg(all(test, not(target_arch = "wasm32")))]
fn media_tools_available() -> bool {
    for tool in ["ffmpeg", "ffprobe"] {
        if std::process::Command::new(tool)
            .arg("-version")
            .output()
            .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
        {
            eprintln!("skipping media test: {tool} not found");
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_validation_rejects_invalid_dimensions_fps_and_empty_path() {
        assert!(matches!(
            VideoConfig::new(0, 64, 60, "out.mp4").expected_frame_bytes(),
            Err(VideoError::InvalidConfig(_))
        ));
        assert!(matches!(
            VideoConfig::new(63, 64, 60, "out.mp4").expected_frame_bytes(),
            Err(VideoError::InvalidConfig(_))
        ));
        assert!(matches!(
            VideoConfig::new(64, 65, 60, "out.mp4").expected_frame_bytes(),
            Err(VideoError::InvalidConfig(_))
        ));
        assert!(matches!(
            VideoConfig::new(64, 64, 0, "out.mp4").expected_frame_bytes(),
            Err(VideoError::InvalidConfig(_))
        ));
        assert!(matches!(
            VideoConfig::new(64, 64, MAX_FPS + 1, "out.mp4").expected_frame_bytes(),
            Err(VideoError::InvalidConfig(_))
        ));
        assert!(matches!(
            VideoConfig::new(64, 64, 60, "").expected_frame_bytes(),
            Err(VideoError::InvalidConfig(_))
        ));
        assert_eq!(
            VideoConfig::new(64, 32, 60, "out.mp4")
                .expected_frame_bytes()
                .unwrap(),
            64 * 32 * 4
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn missing_encoder_binary_returns_encoder_not_found() {
        let config = VideoConfig::new(64, 64, 30, "unused.mp4");
        let err = VideoWriter::open_with_program(
            config,
            std::ffi::OsStr::new("__nonexistent_sgl_ffmpeg__"),
            None,
        )
        .err()
        .expect("missing binary must fail");
        assert!(matches!(err, VideoError::EncoderNotFound(_)));
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn wrong_frame_size_and_moving_marker_round_trip() {
        use std::process::Command;

        if !super::media_tools_available() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("sgl-capture-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("marker.mp4");

        let mut config = VideoConfig::new(64, 32, 30, &path);
        config.quality = VideoQuality::Lossless;
        let mut writer = VideoWriter::open(config).expect("ffmpeg must be installed");

        // Wrong-sized frame returns FrameSizeMismatch without killing the writer.
        assert_eq!(
            writer.write_frame(&[0u8; 10]),
            Err(VideoError::FrameSizeMismatch {
                expected: 64 * 32 * 4,
                actual: 10,
            })
        );
        assert_eq!(writer.frames_written(), 0);

        let total_frames = 10u32;
        for frame_idx in 0..total_frames {
            let mut rgba = vec![0u8; 64 * 32 * 4];
            for px in rgba.chunks_exact_mut(4) {
                px[0] = 16;
                px[1] = 24;
                px[2] = 32;
                px[3] = 255;
            }
            // Place a bright white 4x8 marker block at X = 4 + frame_idx * 5.
            let x0 = (4 + frame_idx * 5) as usize;
            for y in 12..20 {
                for x in x0..x0 + 4 {
                    let off = (y * 64 + x) * 4;
                    rgba[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
            writer.write_frame(&rgba).unwrap();
        }
        assert_eq!(writer.finish().unwrap(), u64::from(total_frames));

        // Verify metadata with ffprobe.
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_packets",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_read_packets",
                "-of",
                "csv=p=0",
            ])
            .arg(&path)
            .output()
            .expect("ffprobe must be installed");
        assert!(probe.status.success());
        let csv = String::from_utf8(probe.stdout).unwrap();
        assert_eq!(csv.trim(), "64,32,30/1,10");

        // Decode frames back to RGBA8 via ffmpeg and verify marker X centers.
        let decoded = Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(&path)
            .args(["-f", "rawvideo", "-pix_fmt", "rgba", "-"])
            .output()
            .unwrap();
        assert!(decoded.status.success());
        let frame_bytes = 64 * 32 * 4;
        assert_eq!(decoded.stdout.len(), frame_bytes * total_frames as usize);

        for frame_idx in 0..total_frames {
            let frame = &decoded.stdout
                [frame_idx as usize * frame_bytes..(frame_idx as usize + 1) * frame_bytes];
            let expected_x = (4 + frame_idx * 5 + 2) as usize;
            let off = (16 * 64 + expected_x) * 4;
            assert!(
                frame[off] > 230 && frame[off + 1] > 230 && frame[off + 2] > 230,
                "frame {frame_idx}: expected bright marker at x={expected_x}, got {:?}",
                &frame[off..off + 4]
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn leading_dash_relative_paths_are_prefixed_for_ffmpeg() {
        use std::path::Path;

        assert_eq!(
            native::ffmpeg_path(Path::new("-clip.mp4")).as_ref(),
            Path::new("./-clip.mp4")
        );
        assert_eq!(
            native::ffmpeg_path(Path::new("-")).as_ref(),
            Path::new("./-")
        );
        assert_eq!(
            native::ffmpeg_path(Path::new("-dir/clip.mp4")).as_ref(),
            Path::new("./-dir/clip.mp4")
        );
        assert_eq!(
            native::ffmpeg_path(Path::new("file:clip.wav")).as_ref(),
            Path::new("./file:clip.wav")
        );
        assert_eq!(
            native::ffmpeg_path(Path::new("dir/file:clip.wav")).as_ref(),
            Path::new("dir/file:clip.wav")
        );
        assert_eq!(
            native::ffmpeg_path(Path::new("clip.mp4")).as_ref(),
            Path::new("clip.mp4")
        );
        let abs = std::env::temp_dir().join("-clip.mp4");
        assert_eq!(native::ffmpeg_path(&abs).as_ref(), abs.as_path());
    }

    #[cfg(unix)]
    #[test]
    fn large_stderr_output_and_leading_dash_arg_never_deadlock() {
        use std::io::Write as _;
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!("sgl-capture-stderr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("mock_ffmpeg.sh");
        {
            let mut file = std::fs::File::create(&script).unwrap();
            file.write_all(
                b"#!/bin/sh\n\
                  if [ \"$1\" = \"-version\" ]; then exit 0; fi\n\
                  for arg in \"$@\"; do last=\"$arg\"; done\n\
                  if [ \"$last\" != \"./-dash.mp4\" ]; then\n\
                    echo \"unexpected output arg: $last\" >&2\n\
                    cat >/dev/null\n\
                    exit 2\n\
                  fi\n\
                  awk 'BEGIN { for (i = 0; i < 3000; i++) print \"encoder diagnostic 0123456789abcdef0123456789abcdef0123456789abcdef\" }' >&2\n\
                  cat >/dev/null\n\
                  exit 1\n",
            )
            .unwrap();
            file.sync_all().unwrap();
        }
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let config = VideoConfig::new(64, 32, 30, "-dash.mp4");
        let mut writer = VideoWriter::open_with_program(config, script.as_os_str(), None)
            .expect("open mock encoder");
        let frame = vec![128u8; 64 * 32 * 4];
        for _ in 0..8 {
            // The mock encoder may still be flooding stderr before consuming stdin;
            // background stderr draining prevents deadlock on both pipes.
            if let Err(err) = writer.write_frame(&frame) {
                let VideoError::EncodeFailed(msg) = err else {
                    panic!("expected EncodeFailed, got {err:?}");
                };
                assert!(
                    msg.contains("encoder diagnostic") && msg.ends_with("... [stderr truncated]"),
                    "unexpected error message: {msg}"
                );
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        }
        let err = writer
            .finish()
            .expect_err("mock encoder exits with status 1");
        let VideoError::EncodeFailed(msg) = err else {
            panic!("expected EncodeFailed, got {err:?}");
        };
        assert!(
            msg.contains("encoder diagnostic") && msg.ends_with("... [stderr truncated]"),
            "unexpected error message: {msg}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
