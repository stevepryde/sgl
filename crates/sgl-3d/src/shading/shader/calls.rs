//! Call graph queries shared by the depth and resource contracts.
use std::collections::HashSet;

/// The function that calls one of `targets` where `root` reaches one,
/// itself or through a function it calls. `material_vertex` may reach no
/// scene depth function: scene depth is the surface function's, and the
/// binding it reads is the blended draws' fragment stage's alone, so a
/// vertex stage that reads it would fail when its pipeline is created.
pub(super) fn reaches(module: &naga::Module, root: &str, targets: &[&str]) -> Option<String> {
    let named = |handle: naga::Handle<naga::Function>| {
        module.functions[handle].name.clone().unwrap_or_default()
    };
    let mut pending: Vec<_> = module
        .functions
        .iter()
        .filter(|&(handle, _)| named(handle) == root)
        .map(|(handle, _)| handle)
        .collect();
    let mut seen = HashSet::new();
    while let Some(handle) = pending.pop() {
        if !seen.insert(handle) {
            continue;
        }
        let mut callees = Vec::new();
        calls(&module.functions[handle].body, &mut callees);
        for callee in callees {
            if targets.contains(&named(callee).as_str()) {
                return Some(named(handle));
            }
            pending.push(callee);
        }
    }
    None
}

/// The functions `block` calls, at any depth, into `callees`.
fn calls(block: &naga::Block, callees: &mut Vec<naga::Handle<naga::Function>>) {
    for statement in block.iter() {
        match statement {
            naga::Statement::Call { function, .. } => callees.push(*function),
            naga::Statement::Block(inner) => calls(inner, callees),
            naga::Statement::If { accept, reject, .. } => {
                calls(accept, callees);
                calls(reject, callees);
            }
            naga::Statement::Switch { cases, .. } => {
                for case in cases {
                    calls(&case.body, callees);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                calls(body, callees);
                calls(continuing, callees);
            }
            _ => {}
        }
    }
}
