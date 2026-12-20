# sgl-wgsl

SGL3D and Velox use this CPU-only library to enforce the
[game shader loop budget](../../specs/sgl3d-architecture.md#rules).
Games normally call the renderer's shader API directly.

`check_loops` takes a validated Naga module and a predicate selecting the
game's functions by name or source span. It checks each selected function
and counts work done by its callees. A counted loop uses an integer
counter, constant start and limit, and a positive constant step in the
continuing block. Nested counts multiply and sequential counts add.
The check rejects loops it cannot bound or calls that exceed 256 iterations.
