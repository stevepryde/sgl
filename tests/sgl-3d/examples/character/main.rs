//! Visual motion test. Run with no arguments to play. --replay follows the original Option E
//! route. --demo drives the live controls. Add --record FILE.mp4 to film.
#[cfg(not(target_arch = "wasm32"))]
mod actions;
#[cfg(not(target_arch = "wasm32"))]
mod controls;
#[cfg(not(target_arch = "wasm32"))]
mod court;
#[cfg(not(target_arch = "wasm32"))]
#[path = "../../fixtures/character/kaze.rs"]
mod kaze;
#[cfg(not(target_arch = "wasm32"))]
mod player;
#[cfg(not(target_arch = "wasm32"))]
mod render;
#[cfg(not(target_arch = "wasm32"))]
mod window;

#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
pub fn asset(file: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures/character")
        .join(file)
}

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> kaze::Result<()> {
    let mut args = std::env::args().skip(1);
    let mut mode = window::Mode::Play;
    let mut path = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--replay" => mode = window::Mode::Replay,
            "--demo" => mode = window::Mode::Demo,
            "--record" => path = Some(args.next().ok_or("expected a video file name")?),
            _ => return Err("usage: character [--replay | --demo] [--record FILE.mp4]".into()),
        }
    }
    if let Some(path) = path {
        window::record(path, mode == window::Mode::Replay)
    } else {
        window::play(mode)
    }
}
