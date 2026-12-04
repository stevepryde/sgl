//! Lanes over the seeded virtual network (netcode.md 14, #268, #269): a
//! small realtime message every tick on lane 0, reliable or unreliable,
//! while lane 1 streams reliable messages (60 KiB, or 4 MiB) as fast as it
//! is admitted, and many small messages on every lane sharing datagrams.
//! Every bound asserted here comes from the network's parameters, the tick,
//! deficit round robin's gap bound and the datagram layout, never from the
//! scheduler's state. Last, the per-poll ceilings across peers (netcode.md
//! 11, #993) beside peers whose messages are consumed and never returned.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::rc::Rc;

use wasm_bindgen_test::wasm_bindgen_test;

use super::packet::{self, Ack, Item, Kind, Nonces, Parsed};
use super::simulated::{SimulatedConfig, SimulatedNetwork, SimulatedTransport};
use super::{DatagramTransport, Endpoint, EndpointConfig, EndpointEvent, MAX_DATAGRAM_BYTES};
use crate::lanes::{Fragment, InboundUsage};
use crate::{Delivery, DisconnectReason, Lane, RELIABLE_LANES, SendError};

const TICK_MS: u64 = 16;
const MAGIC: [u8; 3] = *b"LNS";
const SERVER: SocketAddr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 7_100));
const CLIENT: SocketAddr = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 41_000));
const REALTIME_BYTES: usize = 100;
const BULK_BYTES: usize = 60 * 1024;

fn realtime() -> Lane {
    Lane::DEFAULT
}

fn bulk() -> Lane {
    Lane::new(1).expect("lane 1 exists")
}

/// The client's datagram transport, recording when each realtime message
/// went on the wire, reliable or unreliable.
struct Tap {
    inner: SimulatedTransport,
    transmissions: Rc<RefCell<BTreeMap<u32, Vec<u64>>>>,
}

impl DatagramTransport for Tap {
    fn send(
        &mut self,
        destination: SocketAddr,
        payload: &[u8],
        now_ms: u64,
    ) -> std::io::Result<()> {
        self.inner.send(destination, payload, now_ms)?;
        if let Some(Parsed::Payload { items, .. }) = packet::parse(payload, MAGIC) {
            for item in items {
                if let Item::Reliable { lane, payload, .. } | Item::Unreliable { lane, payload, .. } =
                    item
                    && lane == realtime()
                {
                    let index = u32::from_le_bytes(payload[..4].try_into().expect("indexed"));
                    self.transmissions
                        .borrow_mut()
                        .entry(index)
                        .or_default()
                        .push(now_ms);
                }
            }
        }
        Ok(())
    }

    fn receive(
        &mut self,
        output: &mut [u8],
        now_ms: u64,
    ) -> std::io::Result<Option<(usize, SocketAddr)>> {
        self.inner.receive(output, now_ms)
    }
}

fn indexed(index: u32, len: usize) -> Vec<u8> {
    let mut payload = vec![0x5A; len];
    payload[..4].copy_from_slice(&index.to_le_bytes());
    payload
}

/// Bulk message `index`: seeded pseudo-random bytes after the index, so a
/// misplaced fragment cannot match.
fn bulk_payload(index: u32, len: usize) -> Vec<u8> {
    let mut state = u64::from(index) | 1 << 40;
    let mut payload: Vec<u8> = (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state.to_le_bytes()[0]
        })
        .collect();
    payload[..4].copy_from_slice(&index.to_le_bytes());
    payload
}

fn index_of(payload: &[u8]) -> u32 {
    u32::from_le_bytes(payload[..4].try_into().expect("indexed"))
}

/// What one run observed.
struct Run {
    /// When each realtime message was handed to `send`.
    sent: Vec<u64>,
    /// When the server's poll returned each realtime message, in the order
    /// it did.
    delivered: Vec<(u32, u64)>,
    /// When each realtime message's fragment was transmitted.
    transmissions: BTreeMap<u32, Vec<u64>>,
    bulk_sent: u32,
    bulk_delivered: Vec<u32>,
}

/// Lane 0 weight 8, lane 1 weight 1 (the 8:1 split of netcode.md 14).
fn endpoint_config(max_packets_per_peer_flush: usize) -> EndpointConfig {
    let mut config = EndpointConfig {
        max_packets_per_peer_flush,
        ..EndpointConfig::new(MAGIC)
    };
    config.reliable.lanes[realtime().index()].weight = 8;
    config.reliable.lanes[bulk().index()].weight = 1;
    config
}

/// One tick: advance the clock, poll both ends, then flush both.
fn tick(
    now: &mut u64,
    server: &mut Endpoint<SimulatedTransport>,
    client: &mut Endpoint<Tap>,
) -> (Vec<EndpointEvent>, Vec<EndpointEvent>) {
    *now += TICK_MS;
    let events = server.poll(*now);
    let client_events = client.poll(*now);
    server.flush(*now);
    client.flush(*now);
    (events, client_events)
}

/// The two streams: bulk messages of `bulk_bytes` from the start, and from
/// `bulk_lead_ms` later one `realtime_bytes` message per tick for
/// `realtime_ms` with `delivery` on lane 0.
struct Workload {
    bulk_bytes: usize,
    realtime_bytes: usize,
    bulk_lead_ms: u64,
    realtime_ms: u64,
    delivery: Delivery,
}

/// 60 KiB bulk messages and 100-byte realtime messages.
const fn streams(bulk_lead_ms: u64, realtime_ms: u64, delivery: Delivery) -> Workload {
    Workload {
        bulk_bytes: BULK_BYTES,
        realtime_bytes: REALTIME_BYTES,
        bulk_lead_ms,
        realtime_ms,
        delivery,
    }
}

/// The index of a delivered bulk message, which must be byte for byte the
/// message sent under it.
fn checked_bulk(payload: &[u8], len: usize) -> u32 {
    let index = index_of(payload);
    assert!(
        payload == bulk_payload(index, len),
        "bulk {index} arrived altered"
    );
    index
}

/// Sends bulk messages from `first` until the lane refuses one, which waits
/// in `next` for the next call; returns how many were sent.
fn send_bulk(
    client: &mut Endpoint<Tap>,
    peer: u64,
    next: &mut Option<Vec<u8>>,
    first: u32,
    len: usize,
) -> u32 {
    let mut sent = 0;
    loop {
        let message = next.get_or_insert_with(|| bulk_payload(first + sent, len));
        if client
            .send(peer, Delivery::Reliable(bulk()), message)
            .is_err()
        {
            return sent;
        }
        *next = None;
        sent += 1;
    }
}

/// Runs `workload`; then both streams drain (an unreliable stream for two
/// more seconds). Every bulk message must arrive intact.
fn run(network: SimulatedConfig, seed: u64, config: &EndpointConfig, workload: &Workload) -> Run {
    let &Workload {
        bulk_bytes,
        realtime_bytes,
        bulk_lead_ms,
        realtime_ms,
        delivery,
    } = workload;
    let network = SimulatedNetwork::new(network, seed).expect("valid network");
    let mut server = Endpoint::server(
        network.transport(SERVER),
        config.clone(),
        [u8::try_from(seed).expect("small seeds") | 1; 32],
    )
    .expect("server");
    let transmissions = Rc::new(RefCell::new(BTreeMap::new()));
    let tap = Tap {
        inner: network.transport(CLIENT),
        transmissions: Rc::clone(&transmissions),
    };
    let mut client = Endpoint::client(tap, config.clone()).expect("client");
    let peer = client.start_connect(SERVER, 0, 7).expect("connect");

    let mut now = 0;
    let mut connected = (false, false);
    while connected != (true, true) {
        let (events, client_events) = tick(&mut now, &mut server, &mut client);
        connected.0 |= events
            .iter()
            .any(|event| matches!(event, EndpointEvent::Connected { .. }));
        connected.1 |= client_events.contains(&EndpointEvent::Connected { peer });
        assert!(now < 5_000, "never connected");
    }

    let mut result = Run {
        sent: Vec::new(),
        delivered: Vec::new(),
        transmissions: BTreeMap::new(),
        bulk_sent: 0,
        bulk_delivered: Vec::new(),
    };
    let start = now;
    // The bulk message waiting for admission, built once.
    let mut next_bulk = None;
    let realtime_from = start + bulk_lead_ms;
    let realtime_until = realtime_from + realtime_ms;
    loop {
        let (events, _) = tick(&mut now, &mut server, &mut client);
        for event in events {
            match event {
                EndpointEvent::Message {
                    delivery: got,
                    payload,
                    ..
                } if got == delivery => result.delivered.push((index_of(&payload), now)),
                EndpointEvent::Message {
                    delivery: Delivery::Reliable(lane),
                    payload,
                    ..
                } if lane == bulk() => {
                    result
                        .bulk_delivered
                        .push(checked_bulk(&payload, bulk_bytes));
                }
                other => panic!("unexpected {other:?}"),
            }
        }
        let sending = now < realtime_until;
        if sending && now >= realtime_from {
            let index = u32::try_from(result.sent.len()).expect("few messages");
            client
                .send(peer, delivery, &indexed(index, realtime_bytes))
                .expect("one message per tick fits the realtime lane");
            result.sent.push(now);
        }
        if sending {
            let first = result.bulk_sent;
            result.bulk_sent += send_bulk(&mut client, peer, &mut next_bulk, first, bulk_bytes);
        }
        let realtime_drained = match delivery {
            Delivery::Unreliable(_) => now >= realtime_until + 2_000,
            _ => result.delivered.len() == result.sent.len(),
        };
        let drained = realtime_drained && result.bulk_delivered.len() == result.bulk_sent as usize;
        if !sending && drained {
            break;
        }
        assert!(
            now < realtime_until + 60_000,
            "never drained: {} of {} realtime, {} of {} bulk",
            result.delivered.len(),
            result.sent.len(),
            result.bulk_delivered.len(),
            result.bulk_sent
        );
    }
    result.transmissions = transmissions.take();
    result
}

/// Every message on each lane arrived once and in order.
fn assert_exact(run: &Run) {
    let realtime: Vec<_> = run.delivered.iter().map(|&(index, _)| index).collect();
    let sent = u32::try_from(run.sent.len()).expect("few messages");
    assert_eq!(realtime, (0..sent).collect::<Vec<_>>());
    assert_eq!(run.bulk_delivered, (0..run.bulk_sent).collect::<Vec<_>>());
    assert!(run.bulk_sent > 10, "bulk barely ran: {}", run.bulk_sent);
}

/// Defect: realtime fragments queued behind the bulk lane's backlog at the
/// sender (a FIFO across lanes, a starved or strictly lower-priority lane),
/// or held at the receiver behind bulk fragments still being retransmitted
/// (one sequence space or one reassembly for every lane). Oracle: with each
/// flush sending two datagrams, deficit round robin at 8:1 lets at most one
/// bulk fragment go before a waiting realtime fragment, so every realtime
/// message is first transmitted in the flush right after its `send`; and it
/// is delivered no later than the last transmission of it or an earlier
/// realtime message plus the network's worst delay
/// (`one_way + jitter + reorder_extra`) and one poll tick — lane 0's own
/// retransmissions are the only wait. Run with bulk starting together with
/// realtime and with bulk saturated a second earlier, over 2 % loss and
/// 5 % reordering.
#[wasm_bindgen_test(unsupported = test)]
fn realtime_under_bulk_keeps_the_scheduling_bound() {
    let network = SimulatedConfig {
        one_way_latency_ms: 30,
        jitter_ms: 5,
        loss_per_10k: 200,
        duplicate_per_10k: 0,
        reorder_per_10k: 500,
        reorder_extra_ms: 20,
        max_in_flight_datagrams: 4_096,
        lane_loss_per_10k: [0; RELIABLE_LANES],
    };
    let worst_delay = network.one_way_latency_ms + network.jitter_ms + network.reorder_extra_ms;
    let config = endpoint_config(2);
    for (seed, bulk_lead_ms) in [(11, 0), (12, 1_000)] {
        let run = run(
            network.clone(),
            seed,
            &config,
            &streams(bulk_lead_ms, 20_000, Delivery::Reliable(realtime())),
        );
        assert_exact(&run);
        assert_scheduling_bound(&run, worst_delay, &format!("lead {bulk_lead_ms}"));
    }
}

/// Every realtime message was first transmitted in the flush right after
/// its `send`, and delivered no later than the last transmission of it or
/// an earlier realtime message plus the network's `worst_delay` and one
/// poll tick.
fn assert_scheduling_bound(run: &Run, worst_delay: u64, label: &str) {
    let mut deadline = 0;
    for (&(index, delivered_at), &sent_at) in run.delivered.iter().zip(&run.sent) {
        let transmitted = &run.transmissions[&index];
        assert_eq!(
            transmitted[0],
            sent_at + TICK_MS,
            "{label}: realtime {index} waited for a later flush"
        );
        deadline = deadline.max(transmitted.last().expect("transmitted") + worst_delay);
        assert!(
            delivered_at <= deadline + TICK_MS,
            "{label}: realtime {index} delivered at {delivered_at}, \
             bound {} (sent {sent_at}, transmitted {transmitted:?})",
            deadline + TICK_MS
        );
    }
}

/// Defect (#269): a message far larger than its lane's byte allowance and
/// the reliable window — 4 MiB on a lane admitting 64 KiB — that holds the
/// realtime lane back beyond deficit round robin's bound (a scheduler
/// charging whole messages instead of fragments, or a message fragmented
/// all at once ahead of other lanes), or that arrives altered, twice or
/// out of order. Oracle: the bound of
/// `realtime_under_bulk_keeps_the_scheduling_bound` over a network with
/// 3 % loss, 10 % reordering and 2 % duplication, with a 1 KiB realtime
/// message every tick; each 4 MiB message arrives once, in order, byte for
/// byte.
#[wasm_bindgen_test(unsupported = test)]
fn realtime_beside_4_mib_messages_keeps_the_scheduling_bound() {
    const MESSAGE_BYTES: usize = 4 << 20;
    let network = SimulatedConfig {
        one_way_latency_ms: 30,
        jitter_ms: 5,
        loss_per_10k: 300,
        duplicate_per_10k: 200,
        reorder_per_10k: 1_000,
        reorder_extra_ms: 20,
        max_in_flight_datagrams: 4_096,
        lane_loss_per_10k: [0; RELIABLE_LANES],
    };
    let worst_delay = network.one_way_latency_ms + network.jitter_ms + network.reorder_extra_ms;
    // Four datagrams a flush: fewer than the bulk window, so the bulk lane
    // always has a fragment ready and only the scheduler leaves lane 0 room.
    let mut config = endpoint_config(4);
    config.reliable.max_message_bytes = MESSAGE_BYTES;
    config.reliable.lanes[bulk().index()].outbound_bytes = 64 * 1024;
    let run = run(
        network,
        51,
        &config,
        &Workload {
            bulk_bytes: MESSAGE_BYTES,
            realtime_bytes: 1024,
            bulk_lead_ms: 0,
            realtime_ms: 40_000,
            delivery: Delivery::Reliable(realtime()),
        },
    );
    let sent = u32::try_from(run.sent.len()).expect("few messages");
    let realtime: Vec<_> = run.delivered.iter().map(|&(index, _)| index).collect();
    assert_eq!(realtime, (0..sent).collect::<Vec<_>>());
    assert!(run.bulk_sent >= 2, "bulk barely ran: {}", run.bulk_sent);
    assert_eq!(run.bulk_delivered, (0..run.bulk_sent).collect::<Vec<_>>());
    assert_scheduling_bound(&run, worst_delay, "4 MiB bulk");
}

/// Defect: a lost bulk fragment delaying another lane — one sequence space,
/// window or reassembly shared by every lane, so lane 0 waits for lane 1's
/// retransmissions. Oracle: per-lane independence (netcode.md 10): with
/// half of the bulk lane's items dropped and lane 0's never, every
/// realtime message arrives within `one_way + jitter` of the flush after
/// its `send`, to poll granularity, and the bulk lane still completes
/// exactly and in order.
#[wasm_bindgen_test(unsupported = test)]
fn bulk_loss_never_delays_the_realtime_lane() {
    let mut lane_loss_per_10k = [0; RELIABLE_LANES];
    lane_loss_per_10k[bulk().index()] = 5_000;
    let network = SimulatedConfig {
        one_way_latency_ms: 30,
        jitter_ms: 5,
        loss_per_10k: 0,
        duplicate_per_10k: 0,
        reorder_per_10k: 0,
        reorder_extra_ms: 0,
        max_in_flight_datagrams: 4_096,
        lane_loss_per_10k,
    };
    let bound = network.one_way_latency_ms + network.jitter_ms + 2 * TICK_MS;
    // Half the bulk datagrams vanish; the connection outlives that, as
    // retransmission never ends it.
    let config = endpoint_config(64);
    let run = run(
        network,
        21,
        &config,
        &streams(0, 20_000, Delivery::Reliable(realtime())),
    );
    assert_exact(&run);
    for (&(index, delivered_at), &sent_at) in run.delivered.iter().zip(&run.sent) {
        assert!(
            delivered_at - sent_at <= bound,
            "realtime {index} took {} ms; bound {bound}",
            delivered_at - sent_at
        );
    }
}

/// Defect (#268, design §12): an unreliable message retransmitted, sent
/// twice, delivered twice after a network duplicate, dropped by SGL, or
/// queued behind the bulk lane's backlog. Oracle: the wire and the network
/// parameters — with no loss but 5 % duplication and 5 % reordering, every
/// accepted lane-0 unreliable message goes on the wire exactly once, in the
/// flush right after its `send` (deficit round robin at 8:1 and two
/// datagrams per flush), and is delivered exactly once within the
/// network's worst delay and one poll tick of that transmission; the bulk
/// lane stays exact.
#[wasm_bindgen_test(unsupported = test)]
fn unreliable_under_bulk_is_sent_once_and_keeps_the_scheduling_bound() {
    let network = SimulatedConfig {
        one_way_latency_ms: 30,
        jitter_ms: 5,
        loss_per_10k: 0,
        duplicate_per_10k: 500,
        reorder_per_10k: 500,
        reorder_extra_ms: 20,
        max_in_flight_datagrams: 4_096,
        lane_loss_per_10k: [0; RELIABLE_LANES],
    };
    let worst_delay = network.one_way_latency_ms + network.jitter_ms + network.reorder_extra_ms;
    let run = run(
        network,
        31,
        &endpoint_config(2),
        &streams(0, 20_000, Delivery::Unreliable(realtime())),
    );
    assert_eq!(run.bulk_delivered, (0..run.bulk_sent).collect::<Vec<_>>());
    assert!(run.bulk_sent > 10, "bulk barely ran: {}", run.bulk_sent);
    let mut delivered: Vec<_> = run.delivered.iter().map(|&(index, _)| index).collect();
    delivered.sort_unstable();
    let sent = u32::try_from(run.sent.len()).expect("few messages");
    assert_eq!(
        delivered,
        (0..sent).collect::<Vec<_>>(),
        "each exactly once"
    );
    for &(index, delivered_at) in &run.delivered {
        let sent_at = run.sent[index as usize];
        assert_eq!(
            run.transmissions[&index],
            [sent_at + TICK_MS],
            "unreliable {index} goes out once, in the next flush"
        );
        assert!(
            delivered_at <= sent_at + TICK_MS + worst_delay + TICK_MS,
            "unreliable {index} delivered at {delivered_at}, sent at {sent_at}"
        );
    }
}

/// Defect: an unreliable message retransmitted after loss, or delivered
/// twice when the network duplicates it. Oracle: the wire — over 20 % loss,
/// 10 % duplication and 10 % reordering, every accepted message is
/// transmitted exactly once, and the server delivers only messages that
/// were sent, none twice.
#[wasm_bindgen_test(unsupported = test)]
fn unreliable_over_a_lossy_network_is_at_most_once() {
    let network = SimulatedConfig {
        one_way_latency_ms: 30,
        jitter_ms: 5,
        loss_per_10k: 2_000,
        duplicate_per_10k: 1_000,
        reorder_per_10k: 1_000,
        reorder_extra_ms: 20,
        max_in_flight_datagrams: 4_096,
        lane_loss_per_10k: [0; RELIABLE_LANES],
    };
    let run = run(
        network,
        41,
        &endpoint_config(64),
        &streams(0, 10_000, Delivery::Unreliable(realtime())),
    );
    let sent = u32::try_from(run.sent.len()).expect("few messages");
    for index in 0..sent {
        assert_eq!(
            run.transmissions.get(&index).map(Vec::len),
            Some(1),
            "unreliable {index} transmitted once"
        );
    }
    let mut delivered: Vec<_> = run.delivered.iter().map(|&(index, _)| index).collect();
    delivered.sort_unstable();
    let before = delivered.len();
    delivered.dedup();
    assert_eq!(
        delivered.len(),
        before,
        "an unreliable message delivered twice"
    );
    assert!(delivered.iter().all(|&index| index < sent));
}

/// #637: a closing sender must keep a held final message alive beyond the
/// receiver's timeout. Observe delivery after two seconds of backpressure,
/// followed by `Peer`, with a three-second grace and one-second timeout.
/// If the receiver never makes room, repeated disconnects and keepalives
/// must still end the connection at the original grace deadline.
#[wasm_bindgen_test(unsupported = test)]
#[allow(clippy::too_many_lines)]
fn graceful_close_keeps_held_lane_alive_until_release_or_deadline() {
    for release_after_ms in [Some(2_000), None] {
        let network = SimulatedNetwork::new(
            SimulatedConfig {
                one_way_latency_ms: 0,
                jitter_ms: 0,
                loss_per_10k: 0,
                duplicate_per_10k: 0,
                reorder_per_10k: 0,
                ..SimulatedConfig::default()
            },
            637,
        )
        .unwrap();
        let mut config = EndpointConfig {
            timeout_ms: 1_000,
            close_grace_ms: 3_000,
            ..EndpointConfig::new(MAGIC)
        };
        config.reliable.lanes[realtime().index()].inbound_messages = 1;
        let bounds = config.reliable.lanes[realtime().index()];
        let mut server =
            Endpoint::server(network.transport(SERVER), config.clone(), [63; 32]).unwrap();
        let mut client = Endpoint::client(network.transport(CLIENT), config).unwrap();
        let peer = client.start_connect(SERVER, 0, 7).unwrap();
        assert!(server.poll(0).is_empty());
        assert!(client.poll(0).is_empty());
        assert_eq!(server.poll(0), [EndpointEvent::Connected { peer: 1 }]);
        assert_eq!(client.poll(0), [EndpointEvent::Connected { peer }]);

        client
            .send(peer, Delivery::RELIABLE_ORDERED, b"before")
            .unwrap();
        client
            .send(peer, Delivery::RELIABLE_ORDERED, b"final")
            .unwrap();
        client.disconnect(peer, 10);
        assert_eq!(
            server.poll(10),
            [EndpointEvent::Message {
                peer: 1,
                delivery: Delivery::RELIABLE_ORDERED,
                payload: b"before".to_vec(),
            }]
        );
        server.flush(10);
        assert_eq!(
            client.poll(10),
            [EndpointEvent::Disconnected {
                peer,
                reason: DisconnectReason::Local
            }]
        );

        // Model the receiver's ingress still holding the first message.
        let mut ingress = InboundUsage::default();
        ingress.add(b"before".len(), &bounds);
        let holding = |_, lane| {
            if lane == realtime() {
                ingress
            } else {
                InboundUsage::default()
            }
        };
        let wait_ms = release_after_ms.unwrap_or(3_000);
        for elapsed_ms in (100..wait_ms).step_by(100) {
            let now_ms = 10 + elapsed_ms;
            if elapsed_ms == 1_000 {
                client.disconnect(peer, now_ms);
            }
            client.flush(now_ms);
            let events = server.poll_within(now_ms, holding);
            assert!(events.is_empty(), "after {elapsed_ms} ms: {events:?}");
            server.flush(now_ms);
            assert!(client.poll(now_ms).is_empty());
        }
        assert_eq!(
            client.send(peer, Delivery::RELIABLE_ORDERED, b"late"),
            Err(SendError::Disconnected)
        );

        let now_ms = 10 + wait_ms;
        client.flush(now_ms);
        if release_after_ms.is_some() {
            assert_eq!(
                server.poll(now_ms),
                [EndpointEvent::Message {
                    peer: 1,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: b"final".to_vec(),
                }]
            );
            server.flush(now_ms);
            assert!(client.poll(now_ms).is_empty());
        }
        assert_eq!(
            server.poll_within(now_ms, holding),
            [EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::Peer
            }]
        );
        assert!(server.poll(now_ms + 1).is_empty());
        assert!(client.poll(now_ms + 1).is_empty());
    }
}

/// Every datagram a transport sent, with when.
type Wire = Rc<RefCell<Vec<(u64, Vec<u8>)>>>;

/// The client's datagram transport, recording every datagram it sends.
struct Recorder {
    inner: SimulatedTransport,
    sent: Wire,
}

impl DatagramTransport for Recorder {
    fn send(
        &mut self,
        destination: SocketAddr,
        payload: &[u8],
        now_ms: u64,
    ) -> std::io::Result<()> {
        self.inner.send(destination, payload, now_ms)?;
        self.sent.borrow_mut().push((now_ms, payload.to_vec()));
        Ok(())
    }

    fn receive(
        &mut self,
        output: &mut [u8],
        now_ms: u64,
    ) -> std::io::Result<Option<(usize, SocketAddr)>> {
        self.inner.receive(output, now_ms)
    }
}

/// Bytes `item` takes on the wire (netcode.md 12): a 5-byte header, the
/// 4-byte total a first fragment of several declares, and the payload.
fn wire_len(item: &Item<'_>) -> usize {
    match item {
        Item::Reliable {
            fragment, payload, ..
        } => 5 + payload.len() + if fragment.total().is_some() { 4 } else { 0 },
        Item::Unreliable { payload, .. } | Item::Latest { payload, .. } => 5 + payload.len(),
    }
}

/// Message `index` of `lane`: the lane and index, then filler that differs
/// per message.
fn small_message(lane: usize, index: u32, len: usize) -> Vec<u8> {
    let seed = index.to_le_bytes()[0];
    let mut payload: Vec<u8> = (0..len).map(|at| seed ^ at.to_le_bytes()[0]).collect();
    payload[0] = u8::try_from(lane).expect("few lanes");
    payload[1..5].copy_from_slice(&index.to_le_bytes());
    payload
}

/// Defect: packing that loses, repeats or reorders a lane's messages when
/// several lanes, latest state and fragments of a longer message share
/// datagrams, closes a datagram while the next item still fits, or passes
/// the datagram limit. Oracle: the lane contract (netcode.md 10) and the
/// datagram layout (12) — over 10 % loss, 5 % duplication and 10 %
/// reordering, three 24-byte reliable messages per tick on lanes 0 to 2, a
/// 3,000-byte one every fourth tick on lane 3, thirty 16-byte unreliable
/// ones on lane 2 and a latest state arrive reliable exactly once and in
/// order per lane, unreliable at most once, and latest only newer; and on
/// the wire each datagram but the last of a flush leaves less room than
/// the next one's first item takes.
#[wasm_bindgen_test(unsupported = test)]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn small_messages_on_every_lane_share_datagrams_and_arrive_exactly() {
    const SMALL_LANES: usize = 3;
    const LONG_LANE: usize = 3;
    let lane = |index: usize| Lane::new(index as u8).expect("lane exists");
    let network = SimulatedNetwork::new(
        SimulatedConfig {
            one_way_latency_ms: 30,
            jitter_ms: 5,
            loss_per_10k: 1_000,
            duplicate_per_10k: 500,
            reorder_per_10k: 1_000,
            reorder_extra_ms: 20,
            max_in_flight_datagrams: 4_096,
            lane_loss_per_10k: [0; RELIABLE_LANES],
        },
        61,
    )
    .expect("valid network");
    let config = EndpointConfig::new(MAGIC);
    let mut server =
        Endpoint::server(network.transport(SERVER), config.clone(), [61; 32]).expect("server");
    let wire: Wire = Rc::default();
    let recorder = Recorder {
        inner: network.transport(CLIENT),
        sent: Rc::clone(&wire),
    };
    let mut client = Endpoint::client(recorder, config).expect("client");
    let peer = client.start_connect(SERVER, 0, 7).expect("connect");

    let mut now = 0;
    let (mut server_up, mut client_up) = (false, false);
    while !(server_up && client_up) {
        now += TICK_MS;
        server_up |= server
            .poll(now)
            .iter()
            .any(|event| matches!(event, EndpointEvent::Connected { .. }));
        client_up |= client
            .poll(now)
            .contains(&EndpointEvent::Connected { peer });
        server.flush(now);
        client.flush(now);
        assert!(now < 5_000, "never connected");
    }
    wire.borrow_mut().clear();

    let message_len = |lane: usize| if lane == LONG_LANE { 3_000 } else { 24 };
    let until = now + 4_000;
    let mut queued: [Vec<u32>; RELIABLE_LANES] = Default::default();
    let mut sent = [0u32; RELIABLE_LANES];
    let mut delivered: [Vec<u32>; RELIABLE_LANES] = Default::default();
    let (mut unreliable_sent, mut unreliable) = (0u32, Vec::new());
    let (mut tick, mut latest) = (0u32, Vec::new());
    loop {
        now += TICK_MS;
        for event in server.poll(now) {
            let EndpointEvent::Message {
                delivery, payload, ..
            } = event
            else {
                panic!("unexpected {event:?}");
            };
            let index = index_of(&payload[1..]);
            match delivery {
                Delivery::Reliable(got) => {
                    let lane = got.index();
                    assert_eq!(payload, small_message(lane, index, message_len(lane)));
                    delivered[lane].push(index);
                }
                Delivery::Unreliable(got) => {
                    assert_eq!((got, payload), (lane(2), small_message(9, index, 16)));
                    unreliable.push(index);
                }
                Delivery::LatestState => latest.push(index),
            }
        }
        client.poll(now);
        if now < until {
            for (index, queue) in queued.iter_mut().enumerate().take(SMALL_LANES) {
                queue.extend(sent[index]..sent[index] + 3);
                sent[index] += 3;
            }
            if tick.is_multiple_of(4) {
                queued[LONG_LANE].push(sent[LONG_LANE]);
                sent[LONG_LANE] += 1;
            }
            for _ in 0..30 {
                client
                    .send(
                        peer,
                        Delivery::Unreliable(lane(2)),
                        &small_message(9, unreliable_sent, 16),
                    )
                    .expect("thirty a tick fit the unreliable queue");
                unreliable_sent += 1;
            }
            client
                .send(peer, Delivery::LatestState, &small_message(8, tick, 32))
                .expect("latest state is never refused");
            tick += 1;
        }
        // A refused message waits for a later tick, in order.
        for (index, queue) in queued.iter_mut().enumerate() {
            let accepted = queue
                .iter()
                .take_while(|&&message| {
                    client
                        .send(
                            peer,
                            Delivery::Reliable(lane(index)),
                            &small_message(index, message, message_len(index)),
                        )
                        .is_ok()
                })
                .count();
            queue.drain(..accepted);
        }
        client.flush(now);
        server.flush(now);
        let drained =
            (0..RELIABLE_LANES).all(|index| delivered[index].len() == sent[index] as usize);
        if now >= until + 2_000 && drained {
            break;
        }
        assert!(
            now < until + 60_000,
            "never drained: {delivered:?} of {sent:?}"
        );
    }

    for (index, got) in delivered.iter().enumerate() {
        assert_eq!(*got, (0..sent[index]).collect::<Vec<_>>(), "lane {index}");
    }
    let before = unreliable.len();
    unreliable.sort_unstable();
    unreliable.dedup();
    assert_eq!(unreliable.len(), before, "an unreliable message twice");
    assert!(unreliable.iter().all(|&index| index < unreliable_sent));
    assert!(
        latest.windows(2).all(|pair| pair[0] < pair[1]),
        "{latest:?}"
    );

    // The client receives no lane data, so its datagrams carry no
    // acknowledgements and an item's room is the datagram's own.
    for pair in wire.borrow().windows(2) {
        let [(at, datagram), (next_at, next)] = pair else {
            unreachable!("windows of two");
        };
        assert!(datagram.len() <= MAX_DATAGRAM_BYTES);
        let Some(Parsed::Payload { mut items, .. }) = packet::parse(next, MAGIC) else {
            continue;
        };
        if let Some(first) = items.next()
            && at == next_at
        {
            assert!(
                datagram.len() + wire_len(&first) > MAX_DATAGRAM_BYTES,
                "at {at}: a {}-byte datagram closed before a {}-byte item",
                datagram.len(),
                wire_len(&first)
            );
        }
    }
}

/// A network that hands every datagram to the poll after its send, in the
/// order sent, so a scenario decides exactly what each poll receives.
fn instant_network(seed: u64) -> SimulatedNetwork {
    SimulatedNetwork::new(
        SimulatedConfig {
            one_way_latency_ms: 0,
            jitter_ms: 0,
            loss_per_10k: 0,
            duplicate_per_10k: 0,
            reorder_per_10k: 0,
            reorder_extra_ms: 0,
            max_in_flight_datagrams: 4_096,
            lane_loss_per_10k: [0; RELIABLE_LANES],
        },
        seed,
    )
    .expect("valid network")
}

/// Peer `index`'s address, each in its own /24 so the per-prefix challenge
/// budget never binds.
fn peer_address(index: u8) -> SocketAddr {
    SocketAddrV4::new(Ipv4Addr::new(10, 0, index, 1), 41_000).into()
}

/// Reliable fragments for one datagram: lane, sequence, kind and payload.
type Fragments = Vec<(Lane, u16, Fragment, Vec<u8>)>;

/// Whole messages `indices` on `lane`, each carrying its index and sent
/// under that sequence.
fn wholes(lane: Lane, indices: std::ops::Range<u16>) -> Fragments {
    indices
        .map(|index| (lane, index, Fragment::Whole, index.to_le_bytes().to_vec()))
        .collect()
}

/// The reliable messages `events` hold, as `(peer, lane, index)`; any other
/// event fails.
fn reliable_messages(events: &[EndpointEvent]) -> Vec<(u64, usize, u16)> {
    events
        .iter()
        .map(|event| match event {
            EndpointEvent::Message {
                peer,
                delivery: Delivery::Reliable(lane),
                payload,
            } => (
                *peer,
                lane.index(),
                u16::from_le_bytes(payload[..].try_into().expect("an index")),
            ),
            other => panic!("unexpected {other:?}"),
        })
        .collect()
}

/// A peer driven one datagram at a time: it completes the handshake by
/// hand, sends exactly the fragments a scenario names and acknowledges
/// nothing.
struct RawPeer {
    transport: SimulatedTransport,
    nonces: Nonces,
    /// The server's id for it.
    id: u64,
}

impl RawPeer {
    /// Connects peer `index` while nothing else reaches the server.
    fn connect(
        network: &SimulatedNetwork,
        server: &mut Endpoint<SimulatedTransport>,
        index: u8,
        now: u64,
    ) -> Self {
        let mut transport = network.transport(peer_address(index));
        let mut bytes = Vec::new();
        let request = Nonces {
            client: u64::from(index) + 1,
            server: 0,
        };
        packet::control(&mut bytes, MAGIC, Kind::ConnectRequest, request);
        transport.send(SERVER, &bytes, now).expect("sent");
        assert!(server.poll(now).is_empty());
        let mut buffer = [0; MAX_DATAGRAM_BYTES];
        let (len, _) = transport
            .receive(&mut buffer, now)
            .expect("received")
            .expect("a challenge");
        let Some(Parsed::Control {
            kind: Kind::ConnectChallenge,
            nonces,
        }) = packet::parse(&buffer[..len], MAGIC)
        else {
            panic!("expected a challenge");
        };
        packet::control(&mut bytes, MAGIC, Kind::ConnectConfirm, nonces);
        transport.send(SERVER, &bytes, now).expect("sent");
        let [EndpointEvent::Connected { peer: id }] = server.poll(now)[..] else {
            panic!("expected one connection");
        };
        Self {
            transport,
            nonces,
            id,
        }
    }

    /// Sends `fragments` in one datagram.
    fn send(&mut self, now: u64, fragments: &Fragments) {
        let mut bytes = Vec::new();
        packet::begin_payload(&mut bytes, MAGIC, self.nonces, &[None; RELIABLE_LANES]);
        for (lane, sequence, fragment, payload) in fragments {
            packet::push_reliable(&mut bytes, *lane, *sequence, *fragment, payload);
        }
        assert!(bytes.len() <= MAX_DATAGRAM_BYTES, "one datagram");
        self.transport.send(SERVER, &bytes, now).expect("sent");
    }

    /// `lane`'s newest acknowledgement among the datagrams the server has
    /// sent this peer.
    fn ack(&mut self, lane: Lane, now: u64) -> Option<Ack> {
        let mut buffer = [0; MAX_DATAGRAM_BYTES];
        let mut newest = None;
        while let Some((len, _)) = self.transport.receive(&mut buffer, now).expect("received") {
            if let Some(Parsed::Payload { acks, .. }) = packet::parse(&buffer[..len], MAGIC) {
                newest = acks[lane.index()].or(newest);
            }
        }
        newest
    }
}

/// A server with `config`, a peer it is closing and a peer it is not, in
/// that order of id. The close stays open: the closing peer never
/// acknowledges the message sent before the disconnect.
fn closing_beside_healthy(
    config: EndpointConfig,
    seed: u64,
) -> (Endpoint<SimulatedTransport>, RawPeer, RawPeer) {
    let network = instant_network(seed);
    let mut server = Endpoint::server(network.transport(SERVER), config, [93; 32]).expect("server");
    let closing = RawPeer::connect(&network, &mut server, 1, 0);
    let healthy = RawPeer::connect(&network, &mut server, 2, 0);
    server
        .send(closing.id, Delivery::RELIABLE_ORDERED, b"bye")
        .expect("admitted");
    server.disconnect(closing.id, 1);
    assert_eq!(
        server.poll(1),
        [EndpointEvent::Disconnected {
            peer: closing.id,
            reason: DisconnectReason::Local,
        }]
    );
    (server, closing, healthy)
}

/// `peer`'s whole messages `indices` on lane 0, as `reliable_messages`
/// reports them.
fn lane0_messages(peer: &RawPeer, indices: std::ops::Range<u16>) -> Vec<(u64, usize, u16)> {
    indices.map(|index| (peer.id, 0, index)).collect()
}

/// Defect (#993): a closing peer's messages, consumed as they arrive to
/// keep its window moving and then discarded, counted against the per-poll
/// message ceiling, so another peer's messages arriving later in the poll
/// were held though the caller was handed nothing. Oracle: netcode.md 11 —
/// the ceiling bounds what a poll returns, and nothing a closing peer sends
/// is returned: under a ceiling of four, four messages from a closing peer
/// followed by four from another deliver the other's four in that poll,
/// and the closing peer's lane is acknowledged past all four of its own.
#[wasm_bindgen_test(unsupported = test)]
fn a_closing_peers_arriving_messages_take_no_room_under_the_message_ceiling() {
    const CEILING: u16 = 4;
    let config = EndpointConfig {
        global_reliable_inbound_messages: usize::from(CEILING),
        ..EndpointConfig::new(MAGIC)
    };
    let (mut server, mut closing, mut healthy) = closing_beside_healthy(config, 9_931);
    closing.send(2, &wholes(realtime(), 0..CEILING));
    healthy.send(2, &wholes(realtime(), 0..CEILING));
    assert_eq!(
        reliable_messages(&server.poll(2)),
        lane0_messages(&healthy, 0..CEILING)
    );
    server.flush(2);
    assert_eq!(
        closing.ack(realtime(), 2),
        Some(Ack {
            next: CEILING,
            bits: 0,
            held: false,
        })
    );
}

/// Defect (#993): a closing peer's discarded bytes counted as delivered in
/// the poll, so the next peer's message took the endpoint past
/// `global_reliable_inbound_bytes` and that peer was closed with
/// `InboundOverflow`. Oracle: netcode.md 11 — the byte ceiling counts
/// retained fragments and the messages a poll returns, and a closing peer's
/// are neither once consumed: under a ceiling of one 1,000-byte message, a
/// closing peer's message followed by another peer's delivers the second
/// and closes nobody.
#[wasm_bindgen_test(unsupported = test)]
fn a_closing_peers_arriving_bytes_take_no_room_under_the_byte_ceiling() {
    const BYTES: usize = 1_000;
    let mut config = EndpointConfig {
        global_reliable_inbound_bytes: BYTES,
        ..EndpointConfig::new(MAGIC)
    };
    config.reliable.max_message_bytes = BYTES;
    let (mut server, mut closing, mut healthy) = closing_beside_healthy(config, 9_932);
    let message = vec![0xA5; BYTES];
    let datagram = vec![(realtime(), 0, Fragment::Whole, message.clone())];
    closing.send(2, &datagram);
    healthy.send(2, &datagram);
    assert_eq!(
        server.poll(2),
        [EndpointEvent::Message {
            peer: healthy.id,
            delivery: Delivery::RELIABLE_ORDERED,
            payload: message,
        }]
    );
    assert!(server.poll(3).is_empty(), "nobody overflowed");
    assert_eq!(server.peer_count(), 2);
}

/// Defect (#993): a closing peer's held messages, released at the start of
/// a later poll and discarded, counted against that poll's message ceiling,
/// so messages arriving in it were held. Oracle: netcode.md 11 — a closing
/// peer's fragments wait under the usual limits and are consumed on later
/// polls, returning nothing: under a ceiling of four, a closing peer's four
/// messages arriving behind another peer's four are held, reported so on
/// the wire; the next poll consumes them and still delivers the other
/// peer's next four.
#[wasm_bindgen_test(unsupported = test)]
fn a_closing_peers_released_messages_take_no_room_under_the_message_ceiling() {
    const CEILING: u16 = 4;
    let config = EndpointConfig {
        global_reliable_inbound_messages: usize::from(CEILING),
        ..EndpointConfig::new(MAGIC)
    };
    let (mut server, mut closing, mut healthy) = closing_beside_healthy(config, 9_933);
    healthy.send(2, &wholes(realtime(), 0..CEILING));
    closing.send(2, &wholes(realtime(), 0..CEILING));
    assert_eq!(
        reliable_messages(&server.poll(2)),
        lane0_messages(&healthy, 0..CEILING)
    );
    server.flush(2);
    let held = closing.ack(realtime(), 2).expect("acknowledged");
    assert_eq!((held.next, held.held), (0, true), "held behind the ceiling");

    healthy.send(3, &wholes(realtime(), CEILING..2 * CEILING));
    assert_eq!(
        reliable_messages(&server.poll(3)),
        lane0_messages(&healthy, CEILING..2 * CEILING)
    );
    server.flush(3);
    assert_eq!(
        closing.ack(realtime(), 3),
        Some(Ack {
            next: CEILING,
            bits: 0,
            held: false,
        })
    );
}

/// Defect (#993): messages released from a peer's held lanes counted
/// against the poll's message ceiling though the peer was then closed for
/// the fragments behind them and delivered none, so a later peer's held
/// messages waited another poll. Oracle: netcode.md 11 and the release
/// rule (a peer whose released fragments break the framing rules delivers
/// none) — under a ceiling of three, a peer holding three valid messages
/// with a continuation that has no first fragment behind them, on the
/// last one's lane or on another lane, is closed on release with
/// `ProtocolViolation`, and the poll that closes it delivers all three of
/// the next peer's held messages.
#[wasm_bindgen_test(unsupported = test)]
fn a_violating_peers_released_messages_take_no_room_under_the_message_ceiling() {
    const CEILING: u16 = 3;
    for orphan_lane in [realtime(), bulk()] {
        let network = instant_network(9_934);
        let config = EndpointConfig {
            global_reliable_inbound_messages: usize::from(CEILING),
            ..EndpointConfig::new(MAGIC)
        };
        let mut server =
            Endpoint::server(network.transport(SERVER), config, [94; 32]).expect("server");
        // The violator has the lower id, so its held lanes are released
        // first.
        let mut violator = RawPeer::connect(&network, &mut server, 1, 0);
        let mut healthy = RawPeer::connect(&network, &mut server, 2, 0);

        // Three messages fill the poll; three more are held, the last of
        // them on `orphan_lane` with the orphan behind it.
        let mut datagram = wholes(realtime(), 0..CEILING);
        let orphan_sequence = if orphan_lane == realtime() {
            datagram.extend(wholes(realtime(), CEILING..2 * CEILING));
            2 * CEILING
        } else {
            datagram.extend(wholes(realtime(), CEILING..2 * CEILING - 1));
            datagram.extend(wholes(bulk(), 0..1));
            1
        };
        datagram.push((
            orphan_lane,
            orphan_sequence,
            Fragment::Middle,
            b"orphan".to_vec(),
        ));
        violator.send(1, &datagram);
        healthy.send(1, &wholes(realtime(), 0..CEILING));
        assert_eq!(
            reliable_messages(&server.poll(1)),
            lane0_messages(&violator, 0..CEILING)
        );
        assert_eq!(
            reliable_messages(&server.poll(2)),
            lane0_messages(&healthy, 0..CEILING),
            "orphan on lane {}",
            orphan_lane.index()
        );
        assert_eq!(
            server.poll(3),
            [EndpointEvent::Disconnected {
                peer: violator.id,
                reason: DisconnectReason::ProtocolViolation,
            }]
        );
    }
}

/// A connected client of the mixed run and what the server has had from it.
struct MixedClient {
    endpoint: Endpoint<Recorder>,
    wire: Wire,
    /// The client's id for the server, and the server's for the client.
    peer: u64,
    id: u64,
    /// Per lane: messages its `send` accepted, messages whose fragment it
    /// has put on the wire, and messages the server's poll returned.
    sent: [u16; RELIABLE_LANES],
    on_wire: [u16; RELIABLE_LANES],
    delivered: [u16; RELIABLE_LANES],
    /// The server has disconnected it, with this many of its messages on
    /// the wire; it then sends on without polling, so the server's last
    /// message stays unacknowledged and the close stays open.
    closing: Option<u16>,
}

/// Defect (#993): a message consumed but never returned — a closing peer's,
/// or one released from a peer then closed for its fragments — counting
/// against the per-poll message ceiling on any path, in any order of
/// arrival or of the held lanes' turns. Oracle: netcode.md 11 as work
/// conservation. Over an instant, lossless network every reliable fragment
/// a client has put on the wire is at the server by its next poll, in
/// order, and a lane's own bound (128 messages) cannot bind under a ceiling
/// of six, so only the ceiling makes a connected peer's message wait: a
/// poll that returns fewer than six leaves none waiting. Beside that, no
/// poll returns more than six, every connected peer's lanes arrive once and
/// in order, nothing is returned for a peer after its `disconnect` or its
/// `ProtocolViolation`, and no other peer is closed. Four clients send
/// seeded bursts on every lane; the server disconnects two of them, which
/// keep sending; six raw peers each send valid messages with a
/// continuation that has no first fragment behind them, half of them
/// behind a burst that fills the poll.
#[wasm_bindgen_test(unsupported = test)]
#[allow(clippy::too_many_lines)]
fn discarded_messages_never_leave_deliverable_ones_waiting_under_the_ceiling() {
    const CEILING: usize = 6;
    const SENDING_TICKS: u32 = 160;
    // The first two clients, whose datagrams reach each poll first, so
    // what they send while closing arrives ahead of the other peers'.
    const DISCONNECTS: [(u32, usize); 2] = [(20, 0), (70, 1)];
    const VIOLATIONS: [u32; 6] = [12, 31, 56, 77, 104, 131];
    let network = instant_network(993);
    let config = EndpointConfig {
        global_reliable_inbound_messages: CEILING,
        // Longer than the run, so a disconnected peer stays closing.
        close_grace_ms: 60_000,
        ..EndpointConfig::new(MAGIC)
    };
    let mut server =
        Endpoint::server(network.transport(SERVER), config.clone(), [57; 32]).expect("server");
    let mut violators: Vec<_> = (100..106)
        .map(|index| RawPeer::connect(&network, &mut server, index, 0))
        .collect();
    let mut now = 0;
    let mut clients: Vec<MixedClient> = (0..4)
        .map(|index: u8| {
            let wire: Wire = Rc::default();
            let recorder = Recorder {
                inner: network.transport(peer_address(index)),
                sent: Rc::clone(&wire),
            };
            let mut endpoint = Endpoint::client(recorder, config.clone()).expect("client");
            let peer = endpoint
                .start_connect(SERVER, now, 7 + u64::from(index))
                .expect("connect");
            let (mut id, mut up) = (None, false);
            while id.is_none() || !up {
                now += TICK_MS;
                for event in server.poll(now) {
                    let EndpointEvent::Connected { peer } = event else {
                        panic!("unexpected {event:?}");
                    };
                    id = Some(peer);
                }
                up |= endpoint
                    .poll(now)
                    .contains(&EndpointEvent::Connected { peer });
                server.flush(now);
                endpoint.flush(now);
                assert!(now < 5_000, "never connected");
            }
            wire.borrow_mut().clear();
            MixedClient {
                endpoint,
                wire,
                peer,
                id: id.expect("connected"),
                sent: [0; RELIABLE_LANES],
                on_wire: [0; RELIABLE_LANES],
                delivered: [0; RELIABLE_LANES],
                closing: None,
            }
        })
        .collect();

    let mut seed = 0x993_u64;
    let mut draw = move |bound: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        usize::try_from(seed % bound).expect("small bounds")
    };
    // Peers nothing more may be returned for.
    let mut ended = Vec::new();
    // The tick each violator sent in, and how many of them were held first
    // and so closed on release.
    let mut violated_at: BTreeMap<u64, u32> = BTreeMap::new();
    let mut closed_on_release = 0;
    let (mut polls_at_ceiling, mut polls_below) = (0, 0);
    let mut tick = 0;
    loop {
        tick += 1;
        now += TICK_MS;
        let violation = VIOLATIONS.iter().position(|&at| at == tick);
        for client in &mut clients {
            // A burst one tick in eight, and on every other violator's
            // tick, so those violators arrive behind a full poll and are
            // held.
            let burst = violation.is_some_and(|index| index % 2 == 0) || draw(8) == 0;
            let count = if tick > SENDING_TICKS {
                0
            } else if burst {
                10
            } else {
                draw(2)
            };
            for _ in 0..count {
                let lane = draw(RELIABLE_LANES as u64);
                let delivery = Delivery::Reliable(
                    Lane::new(u8::try_from(lane).expect("few lanes")).expect("lane exists"),
                );
                let index = client.sent[lane];
                // A full lane refuses; that message is simply never sent.
                if client
                    .endpoint
                    .send(client.peer, delivery, &index.to_le_bytes())
                    .is_ok()
                {
                    client.sent[lane] += 1;
                }
            }
            client.endpoint.flush(now);
            for (_, datagram) in client.wire.borrow_mut().drain(..) {
                let Some(Parsed::Payload { items, .. }) = packet::parse(&datagram, MAGIC) else {
                    continue;
                };
                for item in items {
                    let Item::Reliable { lane, payload, .. } = item else {
                        panic!("unexpected {item:?}");
                    };
                    let index = u16::from_le_bytes(payload.try_into().expect("an index"));
                    let on_wire = &mut client.on_wire[lane.index()];
                    *on_wire = (*on_wire).max(index + 1);
                }
            }
        }
        if let Some(index) = violation {
            let mut datagram = wholes(realtime(), 0..2);
            datagram.extend(wholes(bulk(), 0..1));
            datagram.push((bulk(), 1, Fragment::Middle, b"orphan".to_vec()));
            violators[index].send(now, &datagram);
            violated_at.insert(violators[index].id, tick);
        }

        let mut returned = 0;
        for event in server.poll(now) {
            match event {
                EndpointEvent::Message {
                    peer,
                    delivery: Delivery::Reliable(lane),
                    payload,
                } => {
                    returned += 1;
                    assert!(!ended.contains(&peer), "tick {tick}: peer {peer} had ended");
                    // A violator's messages may arrive before the release
                    // that closes it; only clients' are numbered.
                    if let Some(client) = clients.iter_mut().find(|client| client.id == peer) {
                        let delivered = &mut client.delivered[lane.index()];
                        let index = u16::from_le_bytes(payload[..].try_into().expect("an index"));
                        assert_eq!(index, *delivered, "tick {tick}: peer {peer} out of order");
                        *delivered += 1;
                    }
                }
                EndpointEvent::Disconnected {
                    peer,
                    reason: DisconnectReason::Local,
                } => assert!(ended.contains(&peer), "tick {tick}: {peer} not closed here"),
                EndpointEvent::Disconnected {
                    peer,
                    reason: DisconnectReason::ProtocolViolation,
                } => {
                    let sent_at = violated_at.remove(&peer).expect("a violator, once");
                    // Closed on arrival, the next poll reports it; held
                    // first, the poll after that.
                    closed_on_release += u32::from(tick - sent_at >= 2);
                    ended.push(peer);
                }
                other => panic!("tick {tick}: unexpected {other:?}"),
            }
        }
        assert!(returned <= CEILING, "tick {tick}: {returned} in one poll");
        if returned == CEILING {
            polls_at_ceiling += 1;
        } else {
            polls_below += 1;
            for client in clients.iter().filter(|client| client.closing.is_none()) {
                assert_eq!(
                    client.delivered, client.on_wire,
                    "tick {tick}: a poll returning {returned} left peer {} waiting",
                    client.id
                );
            }
        }

        for &(_, index) in DISCONNECTS.iter().filter(|&&(at, _)| at == tick) {
            let client = &mut clients[index];
            server
                .send(client.id, Delivery::RELIABLE_ORDERED, b"bye")
                .expect("admitted");
            server.disconnect(client.id, now);
            client.closing = Some(client.on_wire.iter().sum());
            ended.push(client.id);
        }
        server.flush(now);
        for client in clients.iter_mut().filter(|client| client.closing.is_none()) {
            assert!(client.endpoint.poll(now).is_empty(), "tick {tick}");
        }
        let drained = clients
            .iter()
            .filter(|client| client.closing.is_none())
            .all(|client| client.delivered == client.sent);
        if tick > SENDING_TICKS && drained {
            break;
        }
        assert!(tick < SENDING_TICKS + 400, "never drained");
    }

    // The run exercised what it claims to.
    assert!(violated_at.is_empty(), "every violator was closed");
    assert!(closed_on_release >= 2, "violators closed on release");
    assert!(polls_at_ceiling >= 20 && polls_below >= 20);
    let sent_while_closing: Vec<u16> = clients
        .iter()
        .filter_map(|client| Some(client.on_wire.iter().sum::<u16>() - client.closing?))
        .collect();
    assert!(
        sent_while_closing.iter().any(|&fresh| fresh >= 20),
        "closing peers barely sent: {sent_while_closing:?}"
    );
    assert!(
        clients
            .iter()
            .all(|client| client.sent.iter().sum::<u16>() > 100),
        "clients barely sent"
    );
}
