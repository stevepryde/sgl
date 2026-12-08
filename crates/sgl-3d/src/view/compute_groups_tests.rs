use super::ComputeGroups;
use crate::test_support;

const SHADER: &str = "
@group(0) @binding(0) var<storage, read_write> values: array<u32>;
@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) id: vec3u) {
    values[id.x] = id.x * 3u;
}";

// Plausible defect: a timed run that keeps one pass for every group, so a
// later group's time is charged to the first and its name never reported,
// or one that begins a pass a dispatch, which spends a frame's timed passes
// on a chain. The oracle is the frame's timing report (`GpuTiming`): a run
// of dispatches in groups a, a, b, a reports a with two passes, the two
// that follow one another sharing the first, and b with one.
#[test]
fn a_timed_run_keeps_a_pass_for_each_turn_of_a_group() {
    let Some((device, queue)) = test_support::device_choosing(|adapter| {
        crate::graphics_device::features(adapter)
            | (adapter.features() & wgpu::Features::TIMESTAMP_QUERY)
    }) else {
        return;
    };
    let Some(mut timing) = crate::timing::GpuTiming::new(&device, &queue) else {
        eprintln!("skipping: the device has no timestamp queries");
        return;
    };
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("cs"),
        compilation_options: Default::default(),
        cache: None,
    });
    let values = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4 * 64 * 64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: values.as_entire_binding(),
        }],
    });
    let _ = timing.begin_frame(&device, &queue);
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut passes = ComputeGroups::new(&mut encoder, Some(&timing), "run");
        for name in ["a", "a", "b", "a"] {
            let pass = passes.group(name);
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(64, 1, 1);
        }
    }
    queue.submit([encoder.finish()]);
    timing.submitted(&queue);
    let mut reported = None;
    for _ in 0..8 {
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if let Some(frame) = timing.begin_frame(&device, &queue).next() {
            reported = Some(frame);
            break;
        }
    }
    let frame = reported.expect("the frame's timing completes");
    let groups: Vec<_> = frame
        .passes
        .iter()
        .map(|group| (group.name, group.passes))
        .collect();
    assert_eq!(groups, [("a", 2), ("b", 1)], "{frame:?}");
}
