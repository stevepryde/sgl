//! A stage's run of compute dispatches with no encoder command between them,
//! which may span several of its timing groups. A pass takes its timestamps
//! from its descriptor, and WebGPU writes none within a pass, so a timed
//! frame records each timing group in a pass of its own; an untimed frame,
//! which is every frame of a game that does not profile, records the whole
//! run in one pass (D-184).
use crate::timing::GpuTiming;

pub(crate) struct ComputeGroups<'a> {
    /// The open pass and the group it was begun for. It borrows `encoder`
    /// in all but its type: nothing else reaches the encoder while this
    /// holds it, and the pass ends before another begins.
    pass: Option<(wgpu::ComputePass<'static>, &'static str)>,
    encoder: &'a mut wgpu::CommandEncoder,
    timing: Option<&'a GpuTiming>,
    label: &'static str,
}

impl<'a> ComputeGroups<'a> {
    /// A run into `encoder`, whose one pass in an untimed frame is named
    /// `label`.
    pub fn new(
        encoder: &'a mut wgpu::CommandEncoder,
        timing: Option<&'a GpuTiming>,
        label: &'static str,
    ) -> Self {
        Self {
            pass: None,
            encoder,
            timing,
            label,
        }
    }

    /// The pass that takes the next dispatches of timing group `name`: the
    /// open one in an untimed frame, or while it is `name`'s; else a pass
    /// begun for `name`, after the open one ends.
    pub fn group(&mut self, name: &'static str) -> &mut wgpu::ComputePass<'static> {
        let open = self
            .pass
            .as_ref()
            .is_some_and(|(_, group)| self.timing.is_none() || *group == name);
        if !open {
            self.pass = None;
            let pass = self
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some(if self.timing.is_some() {
                        name
                    } else {
                        self.label
                    }),
                    timestamp_writes: self.timing.and_then(|timing| timing.compute_pass(name)),
                });
            self.pass = Some((pass.forget_lifetime(), name));
        }
        &mut self.pass.as_mut().expect("begun above").0
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[path = "compute_groups_tests.rs"]
mod tests;
