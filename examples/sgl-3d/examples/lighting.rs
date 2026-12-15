//! Run the regression routes, write a replay, or measure uninstrumented GPU passes.
//! See ../LIGHTING.md for controls and the independent reference.
#[cfg(not(target_arch = "wasm32"))]
#[path = "support/lighting/mod.rs"]
mod lighting;

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use lighting::*;
    use serde_json::json;
    use sgl_3d::{
        Renderer, graphics_device,
        timing::{FrameTime, GpuTiming},
    };
    use std::{collections::BTreeMap, path::PathBuf};
    let mut destination = PathBuf::from("target/lighting");
    let mut capture = false;
    let mut timing = false;
    let mut hardware = false;
    let mut routes = ROUTES.to_vec();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--output" => destination = args.next().ok_or("missing output directory")?.into(),
            "--video" => capture = true,
            "--timing" => timing = true,
            "--hardware-ray-tracing" => hardware = true,
            "--route" => {
                let name = args.next().ok_or("missing route")?;
                routes.retain(|route| format!("{route:?}").eq_ignore_ascii_case(&name));
                if routes.is_empty() {
                    return Err(format!("expected one of {ROUTES:?}").into());
                }
            }
            _ => {
                return Err(format!("unknown option {arg}. Use --route {ROUTES:?}, --output DIR, --video, --timing or --hardware-ray-tracing").into());
            }
        }
    }
    if timing && capture {
        return Err("video readback interferes with timings, run separately".into());
    }
    let adapter =
        pollster::block_on(wgpu::Instance::default().request_adapter(&Default::default()))?;
    let info = adapter.get_info();
    let mut features = graphics_device::features(&adapter);
    if timing {
        features |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if hardware {
        let query = graphics_device::ray_tracing_features(&adapter);
        if query.is_empty() {
            return Err("hardware ray queries unavailable on this adapter".into());
        }
        features |= query;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: graphics_device::limits(&adapter),
        required_features: features,
        experimental_features: if hardware {
            // SAFETY: only the explicit opt-in accepts experimental ray queries.
            unsafe { wgpu::ExperimentalFeatures::enabled() }
        } else {
            wgpu::ExperimentalFeatures::disabled()
        },
        ..Default::default()
    }))?;
    std::fs::create_dir_all(&destination)?;
    let size = if timing {
        [1920, 1080]
    } else if capture {
        [576, 384]
    } else {
        SIZE
    };
    let mut failed = false;
    for route in routes {
        let mut renderer = Renderer::new(&device);
        let label = format!("{route:?}").to_lowercase();
        let mut config = settings();
        config.hardware_ray_tracing = hardware;
        if !timing {
            instrument(&mut config);
            config.diagnostics.dynamic_gi = !hardware;
        }
        let mut stage = Stage::new(&device, &queue, &renderer, route, size, config);
        let mut clock =
            timing.then(|| GpuTiming::new(&device, &queue).expect("requested timestamps"));
        let mut writer = if capture {
            Some(sgl_capture::VideoWriter::open(
                sgl_capture::VideoConfig::new(
                    size[0],
                    size[1],
                    60,
                    destination.join(format!("{label}.mp4")),
                ),
            )?)
        } else {
            None
        };
        let mut samples = vec![];
        let mut frames = Vec::<FrameTime>::new();
        let mut probes = vec![];
        let mut issues = vec![];
        let mut previous = None;
        for frame in 0..FRAMES {
            if let Some(clock) = &mut clock {
                frames.extend(clock.begin_frame(&device, &queue));
            }
            let submission = stage.draw(&mut renderer, frame, clock.as_ref());
            if let Some(clock) = &mut clock {
                clock.submitted(&queue);
                // Match the 3D benchmark's two submissions in flight.
                if let Some(oldest) = previous.replace(submission) {
                    device.poll(wgpu::PollType::Wait {
                        submission_index: Some(oldest),
                        timeout: None,
                    })?;
                }
                continue;
            }
            if let Some(writer) = &mut writer {
                writer.write_frame(&sgl_3d::diagnostics::read(
                    &device,
                    &queue,
                    stage.output.texture(),
                    4,
                ))?;
            }
            if checkpoint(route, frame) || !capture || frame % 8 == 0 {
                samples.push(pollster::block_on(stage.measure(frame))?);
            }
            for report in renderer.take_dynamic_gi_reports(&device) {
                let exhausted = report.primary.hardware_exhausted
                    + report.primary.walk_exhausted
                    + report.visibility.hardware_exhausted
                    + report.visibility.walk_exhausted;
                if exhausted > 0 {
                    issues.push(format!(
                        "frame {} exhausted {} ray queries",
                        report.frame, exhausted
                    ));
                }
                probes.push(json!({
                    "frame": report.frame, "cascade": report.cascade, "rays": report.rays,
                    "traced": report.traced_probes, "unblended": report.unblended_probes,
                    "skipped": report.skipped, "scrolled": report.scrolled, "paused": report.paused
                }));
            }
        }
        if let Some(writer) = writer {
            writer.finish()?;
        }
        let actual = renderer.ray_tracing_in_effect(&config, &stage.scene);
        if actual != hardware {
            issues.push("requested ray path did not run".into());
        }
        let mut report = json!({
            "route": label, "device": info.name, "backend": format!("{:?}", info.backend),
            "hardware_ray_tracing": actual, "size": size, "frames": FRAMES
        });
        if let Some(mut clock) = clock {
            // Two device completions drain the final submission and the
            // subsequent timestamp resolve and mapping.
            for _ in 0..2 {
                device.poll(wgpu::PollType::wait_indefinitely())?;
                frames.extend(clock.begin_frame(&device, &queue));
            }
            if frames.is_empty() {
                return Err("no GPU timestamps returned".into());
            }
            report["frame_ms"] = json!(
                frames
                    .iter()
                    .map(|f| [f.frame as f64 - 1., f.total_ms])
                    .collect::<Vec<_>>()
            );
            let mut groups = BTreeMap::new();
            for frame in &frames {
                groups
                    .entry("whole frame")
                    .or_insert_with(Vec::new)
                    .push(frame.total_ms);
                for pass in &frame.passes {
                    groups.entry(pass.name).or_default().push(pass.ms);
                }
            }
            for (name, mut values) in groups {
                values.sort_by(f64::total_cmp);
                let n = values.len();
                report["gpu_ms"][name] = json!({
                    "samples": n, "median": (values[(n - 1) / 2] + values[n / 2]) / 2.,
                    "p95": values[(n * 95).div_ceil(100) - 1], "max": values[n - 1]
                });
            }
            println!("{label} {} GPU ms", report["gpu_ms"]["whole frame"]);
        } else {
            if let Err(error) = validate(route, &samples) {
                issues.push(error);
            }
            if config.diagnostics.dynamic_gi {
                if probes.is_empty() {
                    issues.push("no software ray counters returned".to_string());
                }
                report["probes"] = json!(probes);
            }
            report["samples"] = json!(samples.iter().map(|s| json!({
                "frame": s.frame, "rgb": s.rgb.to_array(), "exposure": s.exposure,
                "wall_mean": s.wall_mean, "wall_deviation": s.wall_deviation,
                "upper_wall": s.upper_wall.to_array(),
                "lower_error": s.lower_error.to_array(),
                "mirror_red": s.mirror_red, "receiver_mean": s.receiver_mean,
                "min_visibility": s.least_visibility, "outside": s.outside, "surfaces": s.surfaces,
            })).collect::<Vec<_>>());
            if matches!(route, Route::Door | Route::Demolition) {
                report["reference_open"] = json!(reference(4.2).to_array());
            }
        }
        for issue in &issues {
            eprintln!("{issue}");
            failed = true;
        }
        report["issues"] = json!(issues);
        let suffix = if timing { "-timings" } else { "" };
        let path = destination.join(format!("{label}{suffix}.json"));
        std::fs::write(&path, serde_json::to_vec_pretty(&report)?)?;
        println!("{}", path.display());
    }
    if failed {
        return Err("lighting regression".into());
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn main() {}
