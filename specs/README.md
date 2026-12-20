# SGL specifications

These documents define the library's required behavior. For usage, start with
[Building games with SGL](../docs/README.md). For repository changes, read
[AGENTS.md](../AGENTS.md) and the contract for the boundary being changed.

| Boundary | Contract |
| --- | --- |
| Game/library ownership and crate dependencies | [Architecture](architecture.md) |
| Languages, runtime, and platform choices | [Stack](stack.md) |
| Deterministic helpers, time, animation, prediction, and replay | [Core](core.md) |
| Kinematic physics: shapes, worlds, queries, the mover | [Physics](physics.md) |
| 2D assets, text, UI, and tool composition | [Client building blocks](client.md) |
| 2D sprite and canvas rendering | [Rendering](rendering.md) |
| 3D spatialization and safe audio playback | [Architecture](architecture.md#requirements), [sgl-audio](../crates/sgl-audio/README.md) |
| Offline fixed-rate video capture and 3D output readback | [Architecture](architecture.md#requirements), [SGL3D](sgl3d.md), [sgl-capture](../crates/sgl-capture/README.md) |
| 3D behavior, rendering development, and roadmap | [SGL3D](sgl3d.md) |
| Independent forward renderer, scene inputs and output | [Velox](velox.md) |
| 3D layers, stages, contracts, and ownership | [SGL3D architecture](sgl3d-architecture.md) |
| Every rule that drops, weakens or withholds temporal history or motion | [SGL3D temporal history](sgl3d-history.md) |
| Controller input and lifecycle | [Input](input.md) |
| Payload transports and delivery guarantees | [Netcode](netcode.md) |
| Game-owned schemas and shared loaders | [Content](content.md) |
| Test oracles, target coverage, and required checks | [Testing](testing.md) |

[The audit log](audits.md) records what each audit and architecture pass
found, what was done and what now guards it; the
[architect skill](../.agents/skills/sgl-architect/SKILL.md) plans changes
against these contracts and runs those passes.

[Decisions](decisions.md) records recent architectural rationale (`D-151`
onward) and indexes foundational decisions, with verbatim older entries (`D-1`
through `D-150`) preserved in [decisions-archive.md](decisions-archive.md). It
includes retired crate names and superseded approaches; use the current
contracts above for implementation. Keep requirement and decision identifiers
stable when editing, so existing references remain meaningful.

When changing a contract, update its package documentation and affected
examples together. A roadmap item is planned work, not an available API;
consult the package guide and implementation before using it.
