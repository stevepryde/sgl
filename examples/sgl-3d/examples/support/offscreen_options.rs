use std::{error::Error, path::PathBuf};

pub(super) struct Options {
    pub output: PathBuf,
    pub frames: u32,
    pub light: f32,
    pub emission: f32,
    pub anisotropy: f32,
    pub alpha: bool,
    pub decals: bool,
    pub motion_blur: bool,
    pub plume: bool,
    pub fog: bool,
    pub cookie: bool,
}
impl Options {
    pub(super) fn parse() -> Result<Self, Box<dyn Error>> {
        let mut options = Self {
            output: "target/sgl-3d-offscreen.png".into(),
            frames: 8,
            light: 3.,
            emission: 2.,
            anisotropy: 0.,
            alpha: false,
            decals: false,
            motion_blur: false,
            plume: false,
            fog: false,
            cookie: false,
        };
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--frames" => {
                    options.frames = args.next().ok_or("--frames requires a count")?.parse()?
                }
                "--light" => {
                    options.light = args
                        .next()
                        .ok_or("--light requires an intensity")?
                        .parse()?
                }
                "--anisotropy" => {
                    options.anisotropy = args
                        .next()
                        .ok_or("--anisotropy requires strength 0..1")?
                        .parse()?;
                }
                "--emission" => {
                    options.emission = args
                        .next()
                        .ok_or("--emission requires an intensity")?
                        .parse()?
                }
                "--alpha" => options.alpha = true,
                "--decals" => options.decals = true,
                "--motion-blur" => options.motion_blur = true,
                "--plume" => options.plume = true,
                "--fog" => options.fog = true,
                "--cookie" => options.cookie = true,
                "--help" | "-h" => {
                    println!(
                        "offscreen [output.png] [--frames N] [--light F] [--emission F] [--anisotropy F] [--alpha] [--decals] [--motion-blur] [--fog] [--plume] [--cookie]"
                    );
                    std::process::exit(0);
                }
                flag if flag.starts_with('-') => {
                    return Err(format!("unknown option {flag}").into());
                }
                _ => options.output = arg.into(),
            }
        }
        if options.frames == 0 {
            return Err("--frames must be at least one".into());
        }
        if !(0.0..=1.0).contains(&options.anisotropy) {
            return Err("anisotropy strength must be finite in 0..1".into());
        }
        if !options.light.is_finite()
            || options.light < 0.
            || !options.emission.is_finite()
            || options.emission < 0.
        {
            return Err("light and emission intensities must be finite and nonnegative".into());
        }
        Ok(options)
    }
}
