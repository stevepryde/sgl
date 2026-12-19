# sgl-net

Opaque-payload networking for native clients, browser clients (`wasm32`), and headless servers, with zero rendering or windowing dependencies. Games own message schemas, serialization, authority, prediction (`sgl_core::prediction`), rooms, and reconnect policy; SGL owns framing, bounded queues, delivery classes, and connection lifecycle.

## Transports & Cargo features

| Need | Entry point | Feature |
| --- | --- | --- |
| In-process client/server (tests, local play) | [`memory_duplex`](src/memory.rs) | Always enabled |
| Native UDP or deterministic simulated datagrams | [`udp`](src/udp/mod.rs) | `udp` *(default; sim/clockless also on `wasm32`)* |
| Native or browser WebSocket | [`websocket`](src/websocket/mod.rs) | `websocket` *(default)* |
| Multiple server transports behind one API | [`ServerIoMux`](src/mux.rs) | Always enabled |

Disable unused transports with `default-features = false` and `features = ["udp"]` or `features = ["websocket"]`. Browsers lack UDP sockets and use WebSocket (single TCP stream, so packet loss delays all lanes together).

## Core API (`ClientIo` / `ServerIo`)

Call `poll(now_ms)`, `send(delivery, bytes)`, `capacity(lane)`, `flush(now_ms)`, and `disconnect` using monotonic `now_ms` from your game clock. Connection IDs are local to one server instance—never persist or put them on the wire.

### Delivery classes

| Class | Guarantees & limits |
| --- | --- |
| `Delivery::Reliable(lane)` | In-order, lossless within one of `RELIABLE_LANES` (4) independent lanes (`RELIABLE_ORDERED` = lane 0). No cross-lane ordering. Supports messages up to `ReliableConfig::max_message_bytes` (default 64 KiB, max `RELIABLE_MESSAGE_BYTES_LIMIT` = 16 MiB; match on both ends) via automatic fragmentation/reassembly. |
| `Delivery::Unreliable(lane)` | Best-effort, unfragmented, at-most-once up to `MAX_UNRELIABLE_BYTES`. Sender never drops accepted messages; unpolled receivers drop oldest unreliable messages while keeping reliable queues intact. |
| `Delivery::LatestState` | Coalescing snapshot channel (newest wins). Sent on every UDP flush regardless of lane congestion; on native WebSocket server, each peer's first message turn per poll delivers its newest latest state ahead of lane backlogs. |

### Flow control, lanes & bounds (`ReliableConfig`)

- **Weighted round-robin:** lanes share bandwidth by message/fragment weight (`ReliableConfig::lanes[i].weight`). Separate bulk transfers from low-latency inputs/events on distinct lanes.
- **Backpressure:** a full queue rejects `send` with `SendError::WouldBlock` without closing the connection or blocking other lanes—retain and retry after `flush`/`poll` (inspect `capacity(lane)`). An empty lane admits one message up to `max_message_bytes` even if smaller `outbound_bytes` is configured (UDP `global_reliable_*_bytes` must still fit one message).
- **Slow receivers:** UDP and native WebSocket pause reads/acks so the sender sees `WouldBlock`. Browser WebSocket cannot apply TCP backpressure, so size inbound bounds for inter-poll bursts; exceeding them disconnects with `DisconnectReason::InboundOverflow`. Oversized WebSocket frames disconnect with `ProtocolViolation`. On either disconnect, previously queued valid messages still drain before `Disconnected`.
- **Throughput note:** UDP keeps at most 32 fragments in flight per lane (~32 reliable messages per RTT—batch small messages or spread across lanes), packs small messages/fragments/acks into `MAX_DATAGRAM_BYTES`, and isolates loss per lane. WebSocket interleaves lanes in 16 KiB frames on one TCP stream.

## Transport specifics

- **UDP socket & lifecycle:** local `WouldBlock`/`ENOBUFS`/interruption leaves datagrams queued for that peer without burning retransmit/backoff budgets (custom `DatagramTransport` reports local exhaustion as `WouldBlock`). Admitted handshake cookies live for the full connection and retire on pre-admission disconnect. `disconnect` stops admission and drains unacked reliable fragments for up to `EndpointConfig::close_grace_ms` (each getting up to `close_retransmits` sends) while continuing acks/keepalives. Dropping an endpoint or calling `ThreadedUdpServer::shutdown` abandons queued sends, transmits best-effort disconnects, and drains queued events followed by `Disconnected { reason: Local }`.
- **WebSocket specifics:** requires non-empty path and a single RFC 6455/7230 HTTP token subprotocol (e.g., `game.v1`). Native client splits `handshake_timeout` across resolved addresses and enables `TCP_NODELAY` best-effort. Native I/O workers bound per-turn reads/events (`max_events_per_poll`).

## Examples, contract & checks

- Fixture examples (test fixtures, not production servers): [browser_probe.rs](../../examples/sgl-net/examples/browser_probe.rs), [ws_fixture_server.rs](../../examples/sgl-net/examples/ws_fixture_server.rs)
- Contract: [specs/netcode.md](../../specs/netcode.md) · Consumer setup: [docs/README.md](../../docs/README.md)
- Checks: `cargo test -p sgl-net -p sgl-net-tests` ([Contributing](../../CONTRIBUTING.md#validate))
