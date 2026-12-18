//! Exercise the public writer through the actual muxer and MP4 demuxer.
use super::{VideoConfig, VideoError, VideoWriter};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

struct Fixture(PathBuf);

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// `frames` samples per channel of stereo signed 16-bit PCM at 48 kHz.
fn stereo_wav_bytes(frames: u32) -> Vec<u8> {
    let data_bytes = frames * 4;
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + data_bytes).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16_u32.to_le_bytes());
    wav.extend(1_u16.to_le_bytes());
    wav.extend(2_u16.to_le_bytes());
    wav.extend(48_000_u32.to_le_bytes());
    wav.extend(192_000_u32.to_le_bytes());
    wav.extend(4_u16.to_le_bytes());
    wav.extend(16_u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(data_bytes.to_le_bytes());
    for i in 0..frames {
        let sample = if i % 100 < 50 { 8000_i16 } else { -8000 };
        wav.extend(sample.to_le_bytes());
        wav.extend((-sample).to_le_bytes());
    }
    wav
}

fn stereo_wav(path: &Path, frames: u32) {
    fs::write(path, stereo_wav_bytes(frames)).unwrap();
}

fn probe_streams(mp4: &Path) -> Vec<(String, f64, u32)> {
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,duration,nb_read_frames",
            "-of",
            "csv=p=0",
        ])
        .arg(mp4.canonicalize().unwrap())
        .output()
        .unwrap();
    assert!(
        probe.status.success(),
        "{}",
        String::from_utf8_lossy(&probe.stderr)
    );
    String::from_utf8(probe.stdout)
        .unwrap()
        .lines()
        .map(|line| {
            let mut parts = line.split(',');
            let codec = parts.next().unwrap().to_owned();
            let duration = parts.next().unwrap().parse::<f64>().unwrap();
            let frames = parts.next().unwrap().parse::<u32>().unwrap();
            assert!(parts.next().is_none(), "unexpected ffprobe line: {line}");
            (codec, duration, frames)
        })
        .collect()
}

fn decoded_audio_peak(mp4: &Path) -> i32 {
    let decoded = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(mp4.canonicalize().unwrap())
        .args(["-vn", "-f", "s16le", "-ac", "2", "-ar", "48000", "-"])
        .output()
        .unwrap();
    assert!(
        decoded.status.success(),
        "{}",
        String::from_utf8_lossy(&decoded.stderr)
    );
    decoded
        .stdout
        .chunks_exact(2)
        .map(|c| i32::from(i16::from_le_bytes([c[0], c[1]])).abs())
        .max()
        .unwrap_or(0)
}

#[test]
fn rejects_empty_missing_and_directory_audio_paths_before_spawning() {
    for path in ["", "missing-sgl-capture-soundtrack.wav", "."] {
        let config = VideoConfig::new(32, 32, 30, "unused.mp4");
        assert!(matches!(
            VideoWriter::open_with_audio(config, path),
            Err(VideoError::InvalidConfig(_))
        ));
    }
}

#[test]
fn muxes_dash_prefixed_short_and_long_wav_as_stereo_aac_in_faststart_mp4() {
    if !super::media_tools_available() {
        return;
    }
    let dir = PathBuf::from(format!("-sgl-capture-audio-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let fixture = Fixture(dir);

    // Case 1: WAV (100 ms) is shorter than video (6 frames @ 30 fps = 200 ms).
    let short_wav = fixture.0.join("short.wav");
    let short_mp4 = fixture.0.join("short.mp4");
    stereo_wav(&short_wav, 4_800);
    let mut writer =
        VideoWriter::open_with_audio(VideoConfig::new(32, 32, 30, &short_mp4), &short_wav).unwrap();
    for _ in 0..6 {
        writer.write_frame(&[128; 32 * 32 * 4]).unwrap();
    }
    assert_eq!(writer.finish().unwrap(), 6);
    let streams = probe_streams(&short_mp4);
    assert_eq!(streams.len(), 2);
    assert_eq!(streams[0].0, "h264");
    assert_eq!(streams[0].2, 6);
    assert!(
        (streams[0].1 - 0.2).abs() < 0.02,
        "video duration {:?}",
        streams[0]
    );
    assert_eq!(streams[1].0, "aac");
    // AAC packet duration at 48 kHz is 1024/48000 (~21.3 ms).
    assert!(
        (streams[1].1 - streams[0].1).abs() < 0.06,
        "short-WAV audio duration {:?} did not match video {:?}",
        streams[1],
        streams[0]
    );
    assert!(
        decoded_audio_peak(&short_mp4) > 2000,
        "expected non-silent decoded soundtrack"
    );

    // Walk top-level boxes so compressed payload bytes cannot fake an atom.
    let bytes = fs::read(&short_mp4).unwrap();
    let mut remaining = bytes.as_slice();
    let mut atoms = Vec::new();
    while !remaining.is_empty() {
        let size = u32::from_be_bytes(remaining[..4].try_into().unwrap()) as usize;
        assert!(size >= 8);
        atoms.push(&remaining[4..8]);
        remaining = &remaining[size..];
    }
    let position = |name: &[u8]| atoms.iter().position(|&atom| atom == name).unwrap();
    assert!(position(b"moov") < position(b"mdat"));

    // Case 2: WAV (600 ms) is longer than video (200 ms) and must trim to video duration.
    let long_wav = fixture.0.join("long.wav");
    let long_mp4 = fixture.0.join("long.mp4");
    stereo_wav(&long_wav, 28_800);
    let mut writer =
        VideoWriter::open_with_audio(VideoConfig::new(32, 32, 30, &long_mp4), &long_wav).unwrap();
    for _ in 0..6 {
        writer.write_frame(&[128; 32 * 32 * 4]).unwrap();
    }
    assert_eq!(writer.finish().unwrap(), 6);
    let streams = probe_streams(&long_mp4);
    assert_eq!(streams.len(), 2);
    assert_eq!(streams[0].0, "h264");
    assert_eq!(streams[0].2, 6);
    assert_eq!(streams[1].0, "aac");
    assert!(
        (streams[1].1 - streams[0].1).abs() < 0.06,
        "long-WAV audio duration {:?} was not trimmed to video {:?}",
        streams[1],
        streams[0]
    );
    assert!(
        decoded_audio_peak(&long_mp4) > 2000,
        "expected non-silent decoded soundtrack for trimmed WAV"
    );
}

#[test]
fn malformed_and_truncated_wav_fail_encoding() {
    if !super::media_tools_available() {
        return;
    }
    let dir = std::env::temp_dir().join(format!("sgl-invalid-audio-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let fixture = Fixture(dir);

    let broken = fixture.0.join("broken.wav");
    fs::write(&broken, b"invalid").unwrap();
    let config = VideoConfig::new(32, 32, 30, fixture.0.join("broken.mp4"));
    let mut writer = VideoWriter::open_with_audio(config, &broken).unwrap();
    let result = writer
        .write_frame(&[128; 32 * 32 * 4])
        .and_then(|()| writer.finish());
    assert!(matches!(result, Err(VideoError::EncodeFailed(_))));

    // A WAV whose header declares 100 ms of PCM but is truncated mid-sample must fail.
    let truncated = fixture.0.join("truncated.wav");
    let mut bytes = stereo_wav_bytes(4_800);
    bytes.truncate(44 + 101);
    fs::write(&truncated, bytes).unwrap();
    let config = VideoConfig::new(32, 32, 30, fixture.0.join("truncated.mp4"));
    let mut writer = VideoWriter::open_with_audio(config, &truncated).unwrap();
    let mut failed = false;
    for _ in 0..6 {
        if let Err(err) = writer.write_frame(&[128; 32 * 32 * 4]) {
            assert!(matches!(err, VideoError::EncodeFailed(_)));
            failed = true;
            break;
        }
    }
    if !failed {
        let err = writer
            .finish()
            .expect_err("truncated WAV must fail encoding");
        assert!(matches!(err, VideoError::EncodeFailed(_)));
    }
}

#[cfg(unix)]
#[test]
fn rejects_hard_linked_audio_and_output_paths() {
    let dir = std::env::temp_dir().join(format!("sgl-hardlink-audio-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    let fixture = Fixture(dir);
    let wav = fixture.0.join("sound.wav");
    let alias = fixture.0.join("alias.mp4");
    stereo_wav(&wav, 480);
    fs::hard_link(&wav, &alias).unwrap();
    let config = VideoConfig::new(32, 32, 30, &alias);
    assert!(matches!(
        VideoWriter::open_with_audio(config, &wav),
        Err(VideoError::InvalidConfig(_))
    ));
}
