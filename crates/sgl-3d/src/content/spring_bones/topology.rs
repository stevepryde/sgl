//! Joint paths and centre legality shared by glTF import and both solver constructors.
use std::ops::Range;

use super::{SpringBonesError, SpringJoint};

pub(in crate::content) struct Topology {
    pub(super) owners: Vec<Option<usize>>,
    pub(super) intermediates: Vec<usize>,
    pub(super) chain_paths: Vec<Vec<Range<usize>>>,
}

/// Preserve the exact input location for importer diagnostics.
pub(in crate::content) struct PathError {
    pub chain: usize,
    pub joint: Option<usize>,
    pub cause: SpringBonesError,
}

pub(in crate::content) fn compile<'a>(
    node_count: usize,
    parent: impl Fn(usize) -> Option<usize>,
    chains: impl Iterator<Item = (&'a [SpringJoint], Option<usize>)> + Clone,
) -> Result<Topology, PathError> {
    let mut owners = vec![None; node_count];
    let mut intermediates = Vec::new();
    let mut chain_paths = Vec::new();
    for (chain, (joints, _)) in chains.clone().enumerate() {
        let mut paths = Vec::with_capacity(joints.len().saturating_sub(1));
        for (joint, &SpringJoint { node, .. }) in joints.iter().enumerate() {
            let error = |cause| PathError {
                chain,
                joint: Some(joint),
                cause,
            };
            if node >= node_count {
                return Err(error(SpringBonesError::ChainNode { chain, node }));
            }
            let mut claim = |at: usize| {
                if let Some(first) = owners[at].replace(chain) {
                    return Err(error(SpringBonesError::SharedNode {
                        first,
                        second: chain,
                        node: at,
                    }));
                }
                Ok(())
            };
            if joint == 0 {
                claim(node)?;
                continue;
            }
            // Walk back to the preceding joint, then store the segment in
            // composition order. Bound walks even for hand-built cyclic rigs.
            let previous = joints[joint - 1].node;
            let start = intermediates.len();
            let mut at = node;
            while at != previous && intermediates.len() - start < node_count {
                intermediates.push(at);
                let Some(next) = parent(at).filter(|&next| next < node_count) else {
                    break;
                };
                at = next;
            }
            if at != previous || node == previous {
                return Err(error(SpringBonesError::NotDescendant { chain, node }));
            }
            intermediates[start..].reverse();
            for &at in &intermediates[start..] {
                claim(at)?;
            }
            paths.push(start..intermediates.len());
        }
        chain_paths.push(paths);
    }

    // Check centres only after every path (including skipped nodes) is owned.
    for (chain, (joints, center)) in chains.enumerate() {
        let Some(node) = center else { continue };
        let error = |cause| PathError {
            chain,
            joint: None,
            cause,
        };
        if node >= node_count {
            return Err(error(SpringBonesError::CenterNode { chain, node }));
        }
        let ancestors = |start| {
            std::iter::successors(start, |&at| parent(at).filter(|&p| p < node_count))
                .take(node_count)
        };
        if !ancestors(joints.first().map(|joint| joint.node)).any(|at| at == node)
            || ancestors(Some(node)).any(|at| owners[at].is_some_and(|owner| owner != chain))
        {
            return Err(error(SpringBonesError::InvalidCenter { chain, node }));
        }
    }
    Ok(Topology {
        owners,
        intermediates,
        chain_paths,
    })
}
