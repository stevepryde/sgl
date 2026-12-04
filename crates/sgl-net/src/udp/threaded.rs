//! Thread-owned native UDP session transport.
//!
//! The worker owns [`UdpServer`] and its socket. The simulation interacts only
//! with bounded queues, matching the WebSocket worker ownership model.
//!
//! The worker sleeps on its socket's readiness (mio) until a datagram
//! arrives, the caller queues a command (a send, a disconnect, stopping
//! admission), or the endpoint's next timer is due
//! ([`Endpoint::next_deadline_ms`]: a retransmission, a keepalive, a
//! timeout, a close), and then takes a turn. Turns are never closer
//! together than [`ThreadedUdpConfig::poll_interval`], which is also how
//! long work one turn leaves for the next waits, so the endpoint's
//! per-poll and per-flush bounds stay rates.
//!
//! The command queue is the only admission point the caller sees: `send`
//! refuses with [`SendError::WouldBlock`] once a lane's allowance is full,
//! and the worker moves a message to the endpoint only when the endpoint
//! has room for it on that lane, so a refusal never ends a connection and
//! nothing accepted is dropped. A lane's traffic is therefore buffered at
//! most twice: once here and once in the endpoint, each within the lane's
//! bounds.
//!
//! Inbound is paced the same way. The worker polls its endpoint within the
//! room each lane's ingress has left under `inbound_messages` and
//! `inbound_bytes`, so a lane whose ingress is full holds its next message
//! in the endpoint's window: the endpoint stops acknowledging that lane and
//! reports it held, the peer's window closes and its `send` eventually
//! returns `WouldBlock`, and the lane resumes once the caller's `poll`
//! drains the ingress. A held fragment is not retransmitted, and both ends
//! keep exchanging keepalives, so a healthy peer is slowed, never
//! disconnected, however late the caller polls.
//!
//! A caller's `disconnect` stops admission at once but keeps what the
//! connection already accepted: the caller's next poll reports the
//! connection `Disconnected { Local }` unless the worker had already
//! queued another end for it, which is reported instead. The worker keeps
//! moving its queued reliable and unreliable messages to the endpoint as
//! room allows, and begins the endpoint's graceful close once none is
//! left. The endpoint's `close_grace_ms` runs from the worker's first turn
//! after the disconnect, so whatever is still queued or unacknowledged
//! when it ends is abandoned. Messages that arrive from the connection
//! meanwhile are acknowledged and dropped: the caller has already seen it
//! end.
//!
//! A connection that ends at the worker instead (the peer closes, times
//! out or breaks the protocol) keeps the messages it delivered before
//! ending: the caller's polls return them first, then its `Disconnected`.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use mio::{Events, Poll, Token, Waker};

use super::session::server_events;
use super::{DatagramTransport, Endpoint, EndpointConfig, UdpServer, UdpSocketTransport};
use crate::lanes::InboundUsage;
use crate::{
    ConnectionId, Delivery, DisconnectReason, Lane, RELIABLE_LANES, ReliableCapacity,
    ReliableConfig, SendError, ServerEvent, ServerIo,
};

/// The worker's own settings; lane bounds come from the endpoint's
/// [`ReliableConfig`].
#[derive(Debug, Clone, Copy)]
pub struct ThreadedUdpConfig {
    /// The least time between two worker turns. The worker sleeps until a
    /// datagram arrives, the caller queues a command or an endpoint timer
    /// is due, and then takes a turn at once if the last began at least
    /// this long ago, or as soon as it has. Work a turn leaves for the next
    /// (sends past a per-flush budget, an acknowledgement's repeat, a
    /// message its lane has no room for) waits this long too. One turn is
    /// one endpoint poll and flush, so `EndpointConfig`'s per-poll and
    /// per-flush bounds are at most that many in each interval. Zero takes
    /// a turn for every wake and retries left-over work without pause.
    pub poll_interval: Duration,
}

impl Default for ThreadedUdpConfig {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_millis(2),
        }
    }
}

/// The server a worker drives: one whose poll delivers on each lane only
/// what fits beside the messages its ingress still holds.
trait WorkerEndpoint: ServerIo {
    /// [`ServerIo::poll`] with `holding(conn, lane)` still waiting for the
    /// caller.
    fn poll_within(
        &mut self,
        now_ms: u64,
        holding: &dyn Fn(ConnectionId, Lane) -> InboundUsage,
    ) -> Vec<ServerEvent>;

    /// [`ServerIo::disconnect`] for a close that began earlier: what `conn`
    /// still holds at `deadline_ms` is abandoned.
    fn disconnect_by(&mut self, conn: ConnectionId, now_ms: u64, deadline_ms: u64);
}

fn endpoint_poll_within<T: DatagramTransport>(
    endpoint: &mut Endpoint<T>,
    now_ms: u64,
    holding: &dyn Fn(ConnectionId, Lane) -> InboundUsage,
) -> Vec<ServerEvent> {
    server_events(endpoint.poll_within(now_ms, |peer, lane| {
        ConnectionId::from_raw(peer).map_or_else(InboundUsage::default, |conn| holding(conn, lane))
    }))
}

impl WorkerEndpoint for UdpServer {
    fn poll_within(
        &mut self,
        now_ms: u64,
        holding: &dyn Fn(ConnectionId, Lane) -> InboundUsage,
    ) -> Vec<ServerEvent> {
        endpoint_poll_within(self.endpoint_mut(), now_ms, holding)
    }

    fn disconnect_by(&mut self, conn: ConnectionId, now_ms: u64, deadline_ms: u64) {
        self.endpoint_mut()
            .disconnect_by(conn.raw(), now_ms, deadline_ms);
    }
}

/// Every lane in order, starting at `first`.
fn lanes_from(first: usize) -> impl Iterator<Item = Lane> {
    (0..RELIABLE_LANES).map(move |offset| lane((first + offset) % RELIABLE_LANES))
}

fn lane(index: usize) -> Lane {
    Lane::new(u8::try_from(index).expect("lane index fits")).expect("index below RELIABLE_LANES")
}

/// One lane's messages and their bytes.
#[derive(Default)]
struct LaneQueue {
    messages: VecDeque<Vec<u8>>,
    bytes: usize,
}

impl LaneQueue {
    fn push(&mut self, payload: Vec<u8>) {
        self.bytes += payload.len();
        self.messages.push_back(payload);
    }

    fn pop(&mut self) -> Option<Vec<u8>> {
        let payload = self.messages.pop_front()?;
        self.bytes -= payload.len();
        Some(payload)
    }
}

struct CommandState {
    /// Connections the worker has announced and not yet seen end.
    live: BTreeSet<ConnectionId>,
    peers: BTreeMap<ConnectionId, PeerCommands>,
    /// Connections the caller disconnected since the worker's last turn.
    disconnects: BTreeSet<ConnectionId>,
    /// Disconnected connections whose queued commands still drain, each
    /// with its close deadline.
    closing: BTreeMap<ConnectionId, u64>,
    stop_admission: bool,
    /// The lane that started the last turn; the next turn starts after it.
    last_first: Option<(ConnectionId, Lane)>,
}

#[derive(Default)]
struct PeerCommands {
    reliable: [LaneQueue; RELIABLE_LANES],
    unreliable: [LaneQueue; RELIABLE_LANES],
    latest: Option<Vec<u8>>,
}

impl PeerCommands {
    fn is_empty(&self) -> bool {
        self.latest.is_none()
            && self
                .reliable
                .iter()
                .chain(&self.unreliable)
                .all(|lane| lane.messages.is_empty())
    }

    fn backlogged(&self, lane: Lane) -> bool {
        !self.reliable[lane.index()].messages.is_empty()
            || !self.unreliable[lane.index()].messages.is_empty()
    }
}

struct CommandQueue {
    state: Mutex<CommandState>,
    reliable: ReliableConfig,
    close_grace_ms: u64,
}

struct PeerIngress {
    reliable: [LaneQueue; RELIABLE_LANES],
    /// Each reliable queue against its lane's inbound bounds.
    reliable_usage: [InboundUsage; RELIABLE_LANES],
    unreliable: [LaneQueue; RELIABLE_LANES],
    latest: Option<Vec<u8>>,
    /// The lane the next drain starts with.
    next_lane: usize,
    /// How the connection ended at the worker, reported once the messages
    /// it delivered before ending have been drained.
    ended: Option<DisconnectReason>,
}

impl PeerIngress {
    fn is_empty(&self) -> bool {
        self.latest.is_none()
            && self
                .reliable
                .iter()
                .chain(&self.unreliable)
                .all(|lane| lane.messages.is_empty())
    }
}

struct IngressState {
    lifecycle: VecDeque<ServerEvent>,
    peers: BTreeMap<ConnectionId, PeerIngress>,
    active: BTreeSet<ConnectionId>,
}

/// Shared worker-to-simulation ingress with independent quotas per peer and
/// lane.
///
/// A noisy peer can exhaust only its own lanes' allowances. Snapshot traffic
/// always occupies one overwrite slot, so a delayed simulation never builds a
/// stale-state backlog.
struct IngressHub {
    state: Mutex<IngressState>,
    reliable: ReliableConfig,
}

impl IngressHub {
    fn new(reliable: &ReliableConfig) -> Self {
        Self {
            state: Mutex::new(IngressState {
                lifecycle: VecDeque::new(),
                peers: BTreeMap::new(),
                active: BTreeSet::new(),
            }),
            reliable: reliable.clone(),
        }
    }

    fn connected(&self, conn: ConnectionId) {
        let mut state = self.state.lock().expect("UDP ingress hub poisoned");
        if state.active.insert(conn) {
            state.peers.insert(
                conn,
                PeerIngress {
                    reliable: Default::default(),
                    reliable_usage: Default::default(),
                    unreliable: Default::default(),
                    latest: None,
                    next_lane: 0,
                    ended: None,
                },
            );
            state.lifecycle.push_back(ServerEvent::Connected { conn });
        }
    }

    /// The connection ended at the worker: what it delivered before ending
    /// still drains, then its end is reported.
    fn disconnected(&self, conn: ConnectionId, reason: DisconnectReason) {
        let mut state = self.state.lock().expect("UDP ingress hub poisoned");
        if state.active.remove(&conn)
            && let Some(peer) = state.peers.get_mut(&conn)
        {
            peer.ended = Some(reason);
        }
    }

    /// The caller ended the connection: if it is still open, its unpolled
    /// messages go and the next drain reports it `Local`. One that already
    /// ended keeps its queued end.
    fn disconnected_by_caller(&self, conn: ConnectionId) {
        let mut state = self.caller_lock();
        if state.active.remove(&conn) {
            state.peers.remove(&conn);
            state.lifecycle.push_back(ServerEvent::Disconnected {
                conn,
                reason: DisconnectReason::Local,
            });
        }
    }

    /// The caller's access. A worker that panicked holding the lock left
    /// what it had queued; the caller keeps draining it until its next poll
    /// joins the worker.
    fn caller_lock(&self) -> MutexGuard<'_, IngressState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The worker has stopped and cannot deliver more. Preserve messages and
    /// ends already queued, and end every connection still active locally.
    fn worker_stopped(&self) {
        let mut state = self.caller_lock();
        for conn in std::mem::take(&mut state.active) {
            if let Some(peer) = state.peers.get_mut(&conn) {
                peer.ended = Some(DisconnectReason::Local);
            }
        }
        self.state.clear_poison();
    }

    /// Each live peer's reliable messages waiting for the caller, per lane:
    /// what the worker's next endpoint poll delivers beside.
    fn holding(&self) -> BTreeMap<ConnectionId, [InboundUsage; RELIABLE_LANES]> {
        let state = self.state.lock().expect("UDP ingress hub poisoned");
        state
            .peers
            .iter()
            .map(|(&conn, peer)| (conn, peer.reliable_usage))
            .collect()
    }

    /// Queues one received message. A reliable one fits its lane's inbound
    /// bounds: the endpoint delivered it within the room [`Self::holding`]
    /// reported, and only the caller's drain has changed the queue since.
    /// An unreliable one makes room by dropping the lane's oldest unpolled
    /// unreliable messages, as a full UDP socket buffer would, and only one
    /// larger than the whole queue (which the endpoint's cap rules out) is
    /// refused.
    fn message(
        &self,
        conn: ConnectionId,
        delivery: Delivery,
        payload: Vec<u8>,
    ) -> Result<(), DisconnectReason> {
        let mut state = self.state.lock().expect("UDP ingress hub poisoned");
        let Some(peer) = state
            .peers
            .get_mut(&conn)
            .filter(|peer| peer.ended.is_none())
        else {
            return Ok(());
        };
        match delivery {
            Delivery::Reliable(lane) => {
                let bounds = &self.reliable.lanes[lane.index()];
                let usage = &mut peer.reliable_usage[lane.index()];
                debug_assert!(
                    usage.admits(payload.len(), bounds),
                    "the endpoint delivered past the ingress's room"
                );
                usage.add(payload.len(), bounds);
                peer.reliable[lane.index()].push(payload);
            }
            Delivery::Unreliable(lane) => {
                let bounds = &self.reliable.lanes[lane.index()];
                let (messages, bytes) = (bounds.unreliable_messages, bounds.unreliable_bytes);
                if payload.len() > bytes {
                    return Err(DisconnectReason::ProtocolViolation);
                }
                let queue = &mut peer.unreliable[lane.index()];
                while queue.messages.len() >= messages || queue.bytes + payload.len() > bytes {
                    queue.pop();
                }
                queue.push(payload);
            }
            Delivery::LatestState => peer.latest = Some(payload),
        }
        Ok(())
    }

    /// Surfaces lifecycle events, then up to a bounded number of reliable
    /// and unreliable messages per peer taken from its lanes in turn, then
    /// its latest state, then its end once nothing it delivered is left.
    fn drain(&self) -> Vec<ServerEvent> {
        let mut state = self.caller_lock();
        let mut output: Vec<_> = state.lifecycle.drain(..).collect();
        let mut ended = Vec::new();
        for (&conn, peer) in &mut state.peers {
            let first = peer.next_lane;
            peer.next_lane = (first + 1) % RELIABLE_LANES;
            let mut taken = 0;
            let mut progressed = true;
            while progressed && taken < LANE_MESSAGES_PER_PEER_PER_POLL {
                progressed = false;
                for lane in lanes_from(first) {
                    for (queue, delivery) in [
                        (&mut peer.reliable, Delivery::Reliable(lane)),
                        (&mut peer.unreliable, Delivery::Unreliable(lane)),
                    ] {
                        if taken == LANE_MESSAGES_PER_PEER_PER_POLL {
                            break;
                        }
                        if let Some(payload) = queue[lane.index()].pop() {
                            if let Delivery::Reliable(_) = delivery {
                                peer.reliable_usage[lane.index()]
                                    .remove(payload.len(), &self.reliable.lanes[lane.index()]);
                            }
                            output.push(ServerEvent::Message {
                                conn,
                                delivery,
                                payload,
                            });
                            taken += 1;
                            progressed = true;
                        }
                    }
                }
            }
            if let Some(payload) = peer.latest.take() {
                output.push(ServerEvent::Message {
                    conn,
                    delivery: Delivery::LatestState,
                    payload,
                });
            }
            if let Some(reason) = peer.ended
                && peer.is_empty()
            {
                output.push(ServerEvent::Disconnected { conn, reason });
                ended.push(conn);
            }
        }
        for conn in ended {
            state.peers.remove(&conn);
        }
        output
    }
}

impl CommandQueue {
    fn new(reliable: &ReliableConfig, close_grace_ms: u64) -> Self {
        Self {
            state: Mutex::new(CommandState {
                live: BTreeSet::new(),
                peers: BTreeMap::new(),
                disconnects: BTreeSet::new(),
                closing: BTreeMap::new(),
                stop_admission: false,
                last_first: None,
            }),
            reliable: reliable.clone(),
            close_grace_ms,
        }
    }

    fn lock(&self) -> MutexGuard<'_, CommandState> {
        self.state.lock().expect("UDP command queue poisoned")
    }

    /// The caller's access. A poisoned lock means the worker panicked, so no
    /// connection is live any more: sends are refused and capacity is zero,
    /// and the caller's next poll joins the worker and reports the ends.
    fn caller_lock(&self) -> MutexGuard<'_, CommandState> {
        self.state.lock().unwrap_or_else(|poisoned| {
            let mut state = poisoned.into_inner();
            state.live.clear();
            state
        })
    }

    fn worker_stopped(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.live.clear();
        state.peers.clear();
        state.disconnects.clear();
        state.closing.clear();
        self.state.clear_poison();
    }

    fn send(&self, id: ConnectionId, delivery: Delivery, payload: &[u8]) -> Result<(), SendError> {
        let mut state = self.caller_lock();
        if !state.live.contains(&id) {
            return Err(SendError::UnknownConnection);
        }
        let max_bytes = match delivery {
            Delivery::Reliable(_) => self.reliable.max_message_bytes,
            Delivery::Unreliable(_) => crate::MAX_UNRELIABLE_BYTES,
            Delivery::LatestState => crate::MAX_LATEST_STATE_BYTES,
        };
        if payload.len() > max_bytes {
            return Err(SendError::PayloadTooLarge);
        }
        let peer = state.peers.entry(id).or_default();
        // Each lane owns its allowances; a full one refuses this send and
        // nothing else.
        match delivery {
            Delivery::Reliable(lane) => {
                let queue = &mut peer.reliable[lane.index()];
                if !self.reliable.lanes[lane.index()]
                    .outbound_admits((queue.messages.len(), queue.bytes), payload.len())
                {
                    return Err(SendError::WouldBlock);
                }
                queue.push(payload.to_vec());
            }
            Delivery::Unreliable(lane) => {
                let bounds = &self.reliable.lanes[lane.index()];
                let queue = &mut peer.unreliable[lane.index()];
                if queue.messages.len() >= bounds.unreliable_messages
                    || queue.bytes + payload.len() > bounds.unreliable_bytes
                {
                    return Err(SendError::WouldBlock);
                }
                queue.push(payload.to_vec());
            }
            // One overwrite slot per peer keeps only current state.
            Delivery::LatestState => peer.latest = Some(payload.to_vec()),
        }
        Ok(())
    }

    fn capacity(&self, id: ConnectionId, lane: Lane) -> ReliableCapacity {
        let state = self.caller_lock();
        if !state.live.contains(&id) {
            return ReliableCapacity::default();
        }
        let held = state.peers.get(&id).map_or((0, 0), |peer| {
            let queue = &peer.reliable[lane.index()];
            (queue.messages.len(), queue.bytes)
        });
        self.reliable.lanes[lane.index()].outbound_capacity(held, self.reliable.max_message_bytes)
    }

    /// The worker announced `id`: the caller may now send to it.
    fn connected(&self, id: ConnectionId) {
        self.lock().live.insert(id);
    }

    /// The connection ended at the worker: its queued commands go with it.
    fn ended(&self, id: ConnectionId) {
        let mut state = self.lock();
        state.live.remove(&id);
        state.peers.remove(&id);
        state.disconnects.remove(&id);
        state.closing.remove(&id);
    }

    /// The caller ended the connection: it admits nothing more, and what it
    /// accepted, except its latest state, still drains.
    fn disconnect(&self, id: ConnectionId) {
        let mut state = self.caller_lock();
        if state.live.remove(&id) {
            if let Some(peer) = state.peers.get_mut(&id) {
                peer.latest = None;
            }
            state.disconnects.insert(id);
        }
    }

    /// Starts the close deadline of each connection the caller disconnected
    /// since the last turn.
    fn begin_closes(&self, now_ms: u64) {
        let mut state = self.lock();
        let begun = std::mem::take(&mut state.disconnects);
        let deadline_ms = now_ms.saturating_add(self.close_grace_ms);
        state
            .closing
            .extend(begun.into_iter().map(|conn| (conn, deadline_ms)));
    }

    fn stop_admission(&self) {
        self.caller_lock().stop_admission = true;
    }

    /// Whether the next turn has commands to move, begin or finish: what
    /// the last turn's endpoint refused, and what the caller queued since.
    fn pending(&self) -> bool {
        let state = self.lock();
        state.stop_admission
            || !state.peers.is_empty()
            || !state.disconnects.is_empty()
            || !state.closing.is_empty()
    }

    /// Moves queued commands to `endpoint` and returns the disconnected
    /// connections with nothing left to move, or whose deadline has passed,
    /// each with its deadline, for the worker to close after the lock is
    /// released (closing flushes and sends datagrams).
    ///
    /// Each lane's messages move in order, reliable ones only once the
    /// endpoint reports room for them on that lane; that report is advisory,
    /// and unreliable room is not reported, so a message the endpoint still
    /// refuses stays at the front for a later turn. Every pass moves at most
    /// one reliable and one unreliable message per backlogged peer and lane,
    /// starting from the one after the last turn's first, so when a shared
    /// endpoint ceiling binds, freed room is shared between every backlogged
    /// peer and lane instead of going to the lowest ids.
    fn apply<S: ServerIo>(&self, endpoint: &mut S, now_ms: u64) -> Vec<(ConnectionId, u64)> {
        let mut state = self.lock();
        if std::mem::take(&mut state.stop_admission) {
            endpoint.stop_admission();
        }
        let backlogged: Vec<_> = state
            .peers
            .iter()
            .flat_map(|(&conn, peer)| {
                lanes_from(0)
                    .filter(|&lane| peer.backlogged(lane))
                    .map(move |lane| (conn, lane))
            })
            .collect();
        let split = state.last_first.map_or(0, |last| {
            backlogged.partition_point(|&stream| stream <= last)
        });
        let mut order = backlogged[split..].to_vec();
        order.extend_from_slice(&backlogged[..split]);
        if let Some(&first) = order.first() {
            state.last_first = Some(first);
        }

        let mut gone = BTreeSet::new();
        let mut blocked = BTreeSet::new();
        loop {
            let mut progressed = false;
            for &(conn, lane) in &order {
                for delivery in [Delivery::Reliable(lane), Delivery::Unreliable(lane)] {
                    if gone.contains(&conn) || blocked.contains(&(conn, delivery)) {
                        continue;
                    }
                    let peer = state.peers.get_mut(&conn).expect("ordered from peers");
                    let queue = match delivery {
                        Delivery::Unreliable(_) => &mut peer.unreliable[lane.index()],
                        _ => &mut peer.reliable[lane.index()],
                    };
                    let Some(payload) = queue.messages.front() else {
                        continue;
                    };
                    if let Delivery::Reliable(_) = delivery {
                        let capacity = endpoint.capacity(conn, lane);
                        if capacity.messages == 0 || capacity.bytes < payload.len() {
                            blocked.insert((conn, delivery));
                            continue;
                        }
                    }
                    match endpoint.send(conn, delivery, payload) {
                        // Admission already bounded the size, so a payload
                        // the endpoint calls too large is dropped rather than
                        // left to wedge the lane.
                        Ok(()) | Err(SendError::PayloadTooLarge) => {
                            queue.pop();
                            progressed = true;
                        }
                        Err(SendError::WouldBlock) => {
                            blocked.insert((conn, delivery));
                        }
                        Err(SendError::UnknownConnection | SendError::Disconnected) => {
                            gone.insert(conn);
                        }
                    }
                }
            }
            if !progressed {
                break;
            }
        }
        let peers: Vec<_> = state.peers.keys().copied().collect();
        for conn in peers {
            if gone.contains(&conn) {
                continue;
            }
            let peer = state.peers.get_mut(&conn).expect("listed from peers");
            if let Some(payload) = peer.latest.take()
                && matches!(
                    endpoint.send(conn, Delivery::LatestState, &payload),
                    Err(SendError::UnknownConnection | SendError::Disconnected)
                )
            {
                gone.insert(conn);
            }
        }
        // A connection the endpoint no longer knows: its `Disconnected`
        // event reaches the caller through ingress.
        for conn in gone {
            state.live.remove(&conn);
            state.peers.remove(&conn);
        }
        state.peers.retain(|_, peer| !peer.is_empty());
        let ready: Vec<_> = state
            .closing
            .iter()
            .filter(|&(conn, &deadline_ms)| {
                !state.peers.contains_key(conn) || now_ms >= deadline_ms
            })
            .map(|(&conn, &deadline_ms)| (conn, deadline_ms))
            .collect();
        for (conn, _) in &ready {
            state.closing.remove(conn);
            state.peers.remove(conn);
        }
        ready
    }
}

/// Most lane messages one [`ThreadedUdpServer`] poll returns per peer, shared
/// across its lanes and both reliable and unreliable messages: the
/// sustainable per-poll rate above which a peer's reliable messages wait and
/// its unreliable messages are shed.
pub const LANE_MESSAGES_PER_PEER_PER_POLL: usize = 32;

/// Simulation-side handle for the UDP worker.
///
/// Each lane's `inbound_messages` and `inbound_bytes` bound what waits for
/// [`ServerIo::poll`]; a peer that sends more between two polls is slowed
/// until the poll makes room, not disconnected.
pub struct ThreadedUdpServer {
    local_addr: SocketAddr,
    commands: Arc<CommandQueue>,
    ingress: Arc<IngressHub>,
    signal: Arc<Signal>,
    waker: Waker,
    worker: Option<JoinHandle<()>>,
}

/// What a server and its worker share besides the queues.
#[derive(Default)]
struct Signal {
    /// A wake is in flight; the worker clears it before each turn.
    woken: AtomicBool,
    /// The server is shutting down: close the endpoint and exit.
    stop: AtomicBool,
}

const SOCKET: Token = Token(0);
const WAKER: Token = Token(1);

impl ThreadedUdpServer {
    /// Bind synchronously so startup failure remains fatal to the caller.
    /// The worker's queues take their lane bounds from
    /// `net_config.reliable`.
    pub fn bind(
        port: u16,
        net_config: EndpointConfig,
        worker_config: ThreadedUdpConfig,
    ) -> io::Result<Self> {
        Self::bind_addr(
            SocketAddr::from(([0, 0, 0, 0], port)),
            net_config,
            worker_config,
        )
    }

    /// Bind an operator-selected address synchronously before starting the worker.
    pub fn bind_addr(
        addr: SocketAddr,
        net_config: EndpointConfig,
        worker_config: ThreadedUdpConfig,
    ) -> io::Result<Self> {
        let reliable = net_config.reliable.clone();
        let close_grace_ms = net_config.close_grace_ms;
        let poll = Poll::new()?;
        let waker = Waker::new(poll.registry(), WAKER)?;
        let mut transport = UdpSocketTransport::bind(addr)?;
        transport.register(poll.registry(), SOCKET)?;
        let endpoint = UdpServer::over(transport, net_config)?;
        let local_addr = endpoint.local_addr()?;
        let commands = Arc::new(CommandQueue::new(&reliable, close_grace_ms));
        let worker_commands = Arc::clone(&commands);
        let ingress = Arc::new(IngressHub::new(&reliable));
        let worker_ingress = Arc::clone(&ingress);
        let signal = Arc::new(Signal::default());
        let worker_signal = Arc::clone(&signal);
        let worker = thread::Builder::new()
            .name("sgl-udp-server".into())
            .spawn(move || {
                run_worker(
                    endpoint,
                    &worker_commands,
                    &worker_ingress,
                    &worker_signal,
                    poll,
                    worker_config.poll_interval,
                );
            })?;
        Ok(Self {
            local_addr,
            commands,
            ingress,
            signal,
            waker,
            worker: Some(worker),
        })
    }

    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Stops the worker, abandons queued sends and notifies its peers. Poll
    /// afterwards to receive the remaining messages and local ends.
    pub fn shutdown(&mut self) {
        self.signal.stop.store(true, Ordering::SeqCst);
        let _ = self.waker.wake();
        self.join_worker();
    }

    /// Wakes the worker for a command just queued. A wake already in
    /// flight covers this one: the worker clears it before the turn that
    /// reads the queue.
    fn wake_worker(&self) {
        if !self.signal.woken.swap(true, Ordering::SeqCst) && self.waker.wake().is_err() {
            self.signal.woken.store(false, Ordering::SeqCst);
        }
    }

    fn join_worker(&mut self) {
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
            self.commands.worker_stopped();
            self.ingress.worker_stopped();
        }
    }
}

impl ServerIo for ThreadedUdpServer {
    fn poll(&mut self, _now_ms: u64) -> Vec<ServerEvent> {
        if self.worker.as_ref().is_some_and(JoinHandle::is_finished) {
            self.join_worker();
        }
        self.ingress.drain()
    }

    fn send(
        &mut self,
        conn: ConnectionId,
        delivery: Delivery,
        payload: &[u8],
    ) -> Result<(), SendError> {
        self.commands.send(conn, delivery, payload)?;
        self.wake_worker();
        Ok(())
    }

    fn capacity(&self, conn: ConnectionId, lane: Lane) -> ReliableCapacity {
        self.commands.capacity(conn, lane)
    }

    fn flush(&mut self, _now_ms: u64) {}

    fn disconnect(&mut self, conn: ConnectionId, _now_ms: u64) {
        disconnect_by_caller(&self.commands, &self.ingress, conn);
        self.wake_worker();
    }

    fn stop_admission(&mut self) {
        self.commands.stop_admission();
        self.wake_worker();
    }
}

impl Drop for ThreadedUdpServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The caller ends `conn`: if it is still open, its next poll reports
/// `Disconnected { Local }` and nothing else about it, while what it
/// accepted drains; an end the worker already queued is reported instead.
/// The ingress records the end first, so an end the worker finds
/// afterwards is not reported.
fn disconnect_by_caller(commands: &CommandQueue, ingress: &IngressHub, conn: ConnectionId) {
    ingress.disconnected_by_caller(conn);
    commands.disconnect(conn);
}

fn run_worker(
    mut endpoint: UdpServer,
    commands: &CommandQueue,
    ingress: &IngressHub,
    signal: &Signal,
    mut poll: Poll,
    poll_interval: Duration,
) {
    let started = Instant::now();
    let mut events = Events::with_capacity(4);
    while !signal.stop.load(Ordering::SeqCst) {
        // A command queued from here on may miss this turn, so its wake
        // must reach the wait below.
        signal.woken.store(false, Ordering::SeqCst);
        let turn = Instant::now();
        let now_ms = u64::try_from(turn.duration_since(started).as_millis()).unwrap_or(u64::MAX);
        worker_tick(&mut endpoint, commands, ingress, now_ms);
        // A poll that stopped at its datagram bound left datagrams whose
        // readiness was already reported.
        let deadline_ms = if endpoint.endpoint().transport().drained() {
            next_turn_ms(endpoint.endpoint(), commands)
        } else {
            Some(now_ms)
        };
        // No turn begins before `earliest`; an interval past the clock's
        // range never elapses.
        let earliest = turn.checked_add(poll_interval);
        let reached = |earliest: Option<Instant>| earliest.is_some_and(|at| Instant::now() >= at);
        // The next turn: when the deadline is due, or at the first wake
        // before it, and in either case no sooner than `earliest`.
        let mut wake_at = deadline_ms
            .and_then(|ms| started.checked_add(Duration::from_millis(ms)))
            .and_then(|due| earliest.map(|earliest| due.max(earliest)));
        loop {
            let timeout = wake_at.map(|at| at.saturating_duration_since(Instant::now()));
            if let Err(error) = poll.poll(&mut events, timeout)
                && error.kind() != io::ErrorKind::Interrupted
            {
                // Readiness itself failed: nothing can be served, and
                // dropping the endpoint ends every peer.
                return;
            }
            if signal.stop.load(Ordering::SeqCst) || reached(earliest) {
                break;
            }
            wake_at = earliest;
        }
    }
}

/// When the worker's next turn is due with no datagram arriving and no
/// wake from the caller: at once (a time not after now) while commands wait
/// for the endpoint, else at the endpoint's next deadline.
fn next_turn_ms<T: DatagramTransport>(
    endpoint: &Endpoint<T>,
    commands: &CommandQueue,
) -> Option<u64> {
    if commands.pending() {
        return Some(0);
    }
    endpoint.next_deadline_ms()
}

/// One worker turn at `now_ms`: surface the endpoint's events into the
/// ingress queues, within the room they have left, report the caller's
/// disconnects, apply the simulation's queued commands to the endpoint,
/// close the disconnected connections they have drained, then flush. The
/// thread calls this on its own clock; tests drive it on theirs.
fn worker_tick<S: WorkerEndpoint>(
    endpoint: &mut S,
    commands: &CommandQueue,
    ingress: &IngressHub,
    now_ms: u64,
) {
    let holding = ingress.holding();
    let holding = |conn: ConnectionId, lane: Lane| {
        holding
            .get(&conn)
            .map_or_else(InboundUsage::default, |usage| usage[lane.index()])
    };
    for event in endpoint.poll_within(now_ms, &holding) {
        match event {
            ServerEvent::Connected { conn } => {
                commands.connected(conn);
                ingress.connected(conn);
            }
            ServerEvent::Disconnected { conn, reason } => {
                commands.ended(conn);
                ingress.disconnected(conn, reason);
            }
            ServerEvent::Message {
                conn,
                delivery,
                payload,
            } => {
                let Err(reason) = ingress.message(conn, delivery, payload) else {
                    continue;
                };
                endpoint.disconnect(conn, now_ms);
                commands.ended(conn);
                ingress.disconnected(conn, reason);
            }
        }
    }

    commands.begin_closes(now_ms);
    for (conn, deadline_ms) in commands.apply(endpoint, now_ms) {
        endpoint.disconnect_by(conn, now_ms, deadline_ms);
    }
    endpoint.flush(now_ms);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::{SOLO_CONNECTION, memory_duplex};
    use crate::udp::packet::{self, Kind, Nonces, Parsed};
    use crate::udp::simulated::{SimulatedConfig, SimulatedNetwork};
    use crate::udp::{ClientEndpoint, ServerEndpoint};
    use crate::{ClientEvent, ClientIo};

    const CLOSE_GRACE_MS: u64 = 1_000;

    fn threaded_pair() -> (
        ThreadedUdpServer,
        super::super::UdpClient,
        ConnectionId,
        Instant,
    ) {
        let mut server = ThreadedUdpServer::bind_addr(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            EndpointConfig::default(),
            ThreadedUdpConfig {
                poll_interval: Duration::from_millis(1),
            },
        )
        .unwrap();
        let mut client = super::super::UdpClient::connect_with_nonce(
            server.local_addr(),
            EndpointConfig::default(),
            0,
            71,
        )
        .unwrap();
        let started = Instant::now();
        let mut connection = None;
        let mut client_connected = false;
        while started.elapsed() < Duration::from_secs(1) {
            let now = u64::try_from(started.elapsed().as_millis()).unwrap();
            for event in server.poll(now) {
                if let ServerEvent::Connected { conn } = event {
                    connection = Some(conn);
                }
            }
            client_connected |= client.poll(now).contains(&ClientEvent::Connected);
            client.flush(now);
            if let Some(conn) = connection
                && client_connected
            {
                return (server, client, conn, started);
            }
            thread::sleep(Duration::from_millis(1));
        }
        panic!("threaded loopback handshake did not complete");
    }

    fn assert_remote_peer_end(mut client: super::super::UdpClient, started: Instant) {
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            let now = u64::try_from(started.elapsed().as_millis()).unwrap();
            let events = client.poll(now);
            if !events.is_empty() {
                assert_eq!(
                    events,
                    [ClientEvent::Disconnected {
                        reason: DisconnectReason::Peer
                    }]
                );
                assert!(client.poll(now).is_empty(), "duplicate end");
                return;
            }
            thread::sleep(Duration::from_millis(1));
        }
        panic!("peer received no disconnect before the 10 s timeout");
    }

    /// A worker interval long enough to tell a wake from a scheduled turn.
    const SLOW_INTERVAL: Duration = Duration::from_millis(600);
    /// The time between probes: longer than the interval, so the worker is
    /// idle and owes no spacing, and 200 ms further round a 600 ms cycle
    /// each time, so three probes fall 200 ms apart in it.
    const PROBE_GAP: Duration = Duration::from_millis(800);
    /// A wake's allowance on a busy machine; under the 200 ms between the
    /// probes' places in a cycle, so a worker that turns on a fixed 600 ms
    /// cycle answers at most one probe of three this fast.
    const PROMPT: Duration = Duration::from_millis(150);

    /// Defect (#994): a worker that sleeps `poll_interval` between turns
    /// whatever arrives, so a datagram waits up to that long to be read
    /// and answered. Oracle: netcode.md 2, the worker wakes for its
    /// socket's readiness. Over real loopback, with a 600 ms interval, each
    /// of three connect requests sent 800 ms apart to an idle worker is
    /// answered with its challenge within 150 ms.
    #[test]
    fn an_idle_worker_answers_a_datagram_at_once() {
        let config = EndpointConfig::default();
        let server = ThreadedUdpServer::bind_addr(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            config.clone(),
            ThreadedUdpConfig {
                poll_interval: SLOW_INTERVAL,
            },
        )
        .unwrap();
        let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        for nonce in 1..=3 {
            thread::sleep(PROBE_GAP);
            let mut request = Vec::new();
            packet::control(
                &mut request,
                config.magic,
                Kind::ConnectRequest,
                Nonces {
                    client: nonce,
                    server: 0,
                },
            );
            let sent = Instant::now();
            socket.send_to(&request, server.local_addr()).unwrap();
            let mut answer = [0; 64];
            let (length, _) = socket.recv_from(&mut answer).expect("a challenge");
            let waited = sent.elapsed();
            assert!(matches!(
                packet::parse(&answer[..length], config.magic),
                Some(Parsed::Control { kind: Kind::ConnectChallenge, nonces })
                    if nonces.client == nonce
            ));
            assert!(waited <= PROMPT, "request {nonce} waited {waited:?}");
        }
    }

    /// Defect: a worker that waits for readiness with datagrams still
    /// unread. Readiness is reported once per arrival, so a datagram left
    /// by a poll that stopped at `max_datagrams_per_poll` raises none, and
    /// would wait for the next arrival. Oracle: netcode.md 2 and 8, a poll
    /// reads a bounded number of datagrams and the worker's turns are
    /// `poll_interval` apart. Over real loopback, with one datagram a poll
    /// and a 600 ms interval, two requests sent together to an idle worker
    /// are both answered: the first within 150 ms, the second by the next
    /// turn, no sooner than 600 ms after it was sent.
    #[test]
    fn a_datagram_past_the_poll_bound_is_read_on_the_next_turn() {
        let config = EndpointConfig {
            max_datagrams_per_poll: 1,
            ..EndpointConfig::default()
        };
        let server = ThreadedUdpServer::bind_addr(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            config.clone(),
            ThreadedUdpConfig {
                poll_interval: SLOW_INTERVAL,
            },
        )
        .unwrap();
        let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        thread::sleep(PROBE_GAP);
        let sent = Instant::now();
        for nonce in [1, 2] {
            let mut request = Vec::new();
            packet::control(
                &mut request,
                config.magic,
                Kind::ConnectRequest,
                Nonces {
                    client: nonce,
                    server: 0,
                },
            );
            socket.send_to(&request, server.local_addr()).unwrap();
        }
        let mut answer = [0; 64];
        let mut waits = [Duration::ZERO; 2];
        for (nonce, waited) in (1..).zip(&mut waits) {
            let (length, _) = socket.recv_from(&mut answer).expect("a challenge");
            *waited = sent.elapsed();
            assert!(matches!(
                packet::parse(&answer[..length], config.magic),
                Some(Parsed::Control { kind: Kind::ConnectChallenge, nonces })
                    if nonces.client == nonce
            ));
        }
        assert!(waits[0] <= PROMPT, "the first waited {:?}", waits[0]);
        assert!(waits[1] >= SLOW_INTERVAL, "the second took {:?}", waits[1]);
    }

    /// Defect (#994): a worker that leaves a queued message until its next
    /// scheduled turn; or one that, woken by every datagram, takes turns
    /// closer together than `poll_interval`, so the endpoint's per-poll and
    /// per-flush bounds stop being rates. Oracle: netcode.md 2, the worker
    /// wakes for the caller's commands and keeps its turns `poll_interval`
    /// apart. Over real loopback, with a 600 ms interval and keepalives a
    /// minute apart: the handshake's two server turns (the request's and
    /// the confirm's) take at least 600 ms, and each of three unreliable
    /// messages queued 800 ms apart on the idle connection reaches the
    /// client within 150 ms.
    #[test]
    fn an_idle_worker_sends_a_queued_message_at_once_and_keeps_its_turns_apart() {
        let config = EndpointConfig {
            keepalive_ms: 60_000,
            timeout_ms: 120_000,
            ..EndpointConfig::default()
        };
        let mut server = ThreadedUdpServer::bind_addr(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            config.clone(),
            ThreadedUdpConfig {
                poll_interval: SLOW_INTERVAL,
            },
        )
        .unwrap();
        let started = Instant::now();
        let now = || u64::try_from(started.elapsed().as_millis()).unwrap();
        let mut client =
            super::super::UdpClient::connect_with_nonce(server.local_addr(), config, 0, 73)
                .unwrap();
        let (mut conn, mut client_connected) = (None, false);
        while conn.is_none() || !client_connected {
            assert!(started.elapsed() < Duration::from_secs(5), "no handshake");
            for event in server.poll(now()) {
                if let ServerEvent::Connected { conn: connected } = event {
                    conn = Some(connected);
                }
            }
            client_connected |= client.poll(now()).contains(&ClientEvent::Connected);
            client.flush(now());
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            started.elapsed() >= SLOW_INTERVAL,
            "connected after {:?}",
            started.elapsed()
        );
        let conn = conn.expect("connected");

        // A confirm the client repeated may still be answered, one interval
        // after the turn that connected it.
        thread::sleep(SLOW_INTERVAL);
        for number in 0..3_u8 {
            thread::sleep(PROBE_GAP);
            let sent = Instant::now();
            server
                .send(conn, Delivery::Unreliable(Lane::DEFAULT), &[number])
                .unwrap();
            let waited = loop {
                let events = client.poll(now());
                if !events.is_empty() {
                    assert_eq!(
                        events,
                        [ClientEvent::Message {
                            delivery: Delivery::Unreliable(Lane::DEFAULT),
                            payload: vec![number],
                        }]
                    );
                    break sent.elapsed();
                }
                assert!(sent.elapsed() < Duration::from_secs(3), "never arrived");
                thread::sleep(Duration::from_millis(1));
            };
            assert!(waited <= PROMPT, "message {number} waited {waited:?}");
        }
    }

    #[test]
    fn dropping_a_threaded_server_notifies_its_client() {
        let (server, client, _, started) = threaded_pair();
        drop(server);
        assert_remote_peer_end(client, started);
    }

    #[test]
    fn shutting_down_a_threaded_server_notifies_peers_and_ends_local_admission_once() {
        let (mut server, client, conn, started) = threaded_pair();
        server.shutdown();
        server.shutdown();
        assert_eq!(
            server.poll(0),
            [ServerEvent::Disconnected {
                conn,
                reason: DisconnectReason::Local
            }]
        );
        assert!(server.poll(0).is_empty());
        assert_eq!(
            server.send(conn, Delivery::RELIABLE_ORDERED, b"after shutdown"),
            Err(SendError::UnknownConnection)
        );
        assert_remote_peer_end(client, started);
    }

    // Kill the real I/O worker at its command lock. Its endpoint unwinds and
    // drops; poll must recover the poisoned shared state, surface the local
    // failure exactly once and retain a message received before it failed.
    #[test]
    fn a_panicked_worker_ends_live_connections_and_preserves_received_messages() {
        let (mut server, mut client, conn, started) = threaded_pair();
        let mut second = super::super::UdpClient::connect_with_nonce(
            server.local_addr(),
            EndpointConfig::default(),
            0,
            72,
        )
        .unwrap();
        let second_conn = {
            let deadline = Instant::now() + Duration::from_secs(1);
            let mut connection = None;
            let mut connected = false;
            loop {
                let now = u64::try_from(started.elapsed().as_millis()).unwrap();
                for event in server.poll(now) {
                    if let ServerEvent::Connected { conn } = event {
                        connection = Some(conn);
                    }
                }
                connected |= second.poll(now).contains(&ClientEvent::Connected);
                client.poll(now);
                client.flush(now);
                second.flush(now);
                if let Some(conn) = connection
                    && connected
                {
                    break conn;
                }
                assert!(Instant::now() < deadline, "second client never connected");
                thread::sleep(Duration::from_millis(1));
            }
        };
        client
            .send(Delivery::RELIABLE_ORDERED, b"before panic")
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            let now = u64::try_from(started.elapsed().as_millis()).unwrap();
            client.flush(now);
            client.poll(now);
            if server
                .ingress
                .state
                .lock()
                .unwrap()
                .peers
                .get(&conn)
                .is_some_and(|peer| !peer.reliable[0].messages.is_empty())
            {
                break;
            }
            assert!(Instant::now() < deadline, "worker did not receive message");
            thread::sleep(Duration::from_millis(1));
        }
        let commands = Arc::clone(&server.commands);
        assert!(
            thread::spawn(move || {
                let _guard = commands.state.lock().unwrap();
                panic!("injected command-state panic");
            })
            .join()
            .is_err()
        );
        while !server.worker.as_ref().unwrap().is_finished() {
            assert!(Instant::now() < deadline, "worker did not fail");
            thread::sleep(Duration::from_millis(1));
        }
        // Before the poll that joins the worker, the caller sees no live
        // connection rather than a panic.
        assert_eq!(
            server.send(conn, Delivery::RELIABLE_ORDERED, b"before poll"),
            Err(SendError::UnknownConnection)
        );
        assert_eq!(
            server.capacity(conn, Lane::DEFAULT),
            ReliableCapacity::default()
        );
        assert_eq!(
            server.poll(0),
            [
                ServerEvent::Message {
                    conn,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: b"before panic".to_vec()
                },
                ServerEvent::Disconnected {
                    conn,
                    reason: DisconnectReason::Local
                },
                ServerEvent::Disconnected {
                    conn: second_conn,
                    reason: DisconnectReason::Local
                },
            ]
        );
        assert!(server.poll(0).is_empty());
        assert_eq!(
            server.send(conn, Delivery::RELIABLE_ORDERED, b"after panic"),
            Err(SendError::UnknownConnection)
        );
        assert_remote_peer_end(client, started);
        assert_remote_peer_end(second, started);
    }

    /// A worker that panics holding the ingress lock (its message
    /// assertion, say) may still be unwinding at the caller's next poll,
    /// which drains before joining it. Oracle: that drain returns what the
    /// worker queued instead of panicking.
    #[test]
    fn a_poisoned_ingress_still_drains_what_the_worker_queued() {
        let ingress = Arc::new(IngressHub::new(&ReliableConfig::DEFAULT));
        ingress.connected(SOLO_CONNECTION);
        ingress
            .message(
                SOLO_CONNECTION,
                Delivery::RELIABLE_ORDERED,
                b"queued".to_vec(),
            )
            .unwrap();
        let worker = Arc::clone(&ingress);
        assert!(
            thread::spawn(move || {
                let _guard = worker.state.lock().unwrap();
                panic!("injected ingress panic");
            })
            .join()
            .is_err()
        );
        assert_eq!(
            ingress.drain(),
            [
                ServerEvent::Connected {
                    conn: SOLO_CONNECTION
                },
                ServerEvent::Message {
                    conn: SOLO_CONNECTION,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: b"queued".to_vec(),
                },
            ]
        );
    }

    fn payloads(events: &[ClientEvent], wanted: Delivery) -> Vec<Vec<u8>> {
        events
            .iter()
            .filter_map(|event| match event {
                ClientEvent::Message { delivery, payload } if *delivery == wanted => {
                    Some(payload.clone())
                }
                _ => None,
            })
            .collect()
    }

    /// The worker turn is the whole thread minus its clock: endpoint events
    /// reach the ingress queues, queued commands reach the endpoint (latest
    /// state coalesced, reliable in order), and a disconnect command closes
    /// the peer and reports it — all at an injected `now_ms`, over the
    /// memory duplex, with no socket or thread.
    #[test]
    fn worker_tick_relays_events_in_and_commands_out() {
        let commands = CommandQueue::new(&ReliableConfig::DEFAULT, CLOSE_GRACE_MS);
        let ingress = IngressHub::new(&ReliableConfig::DEFAULT);
        let (mut client, mut server) = memory_duplex();

        client
            .send(Delivery::RELIABLE_ORDERED, b"hello")
            .expect("queue hello");
        client.flush(0);
        worker_tick(&mut server, &commands, &ingress, 0);
        let events = ingress.drain();
        assert!(
            matches!(
                &events[..],
                [
                    ServerEvent::Connected { conn },
                    ServerEvent::Message { conn: from, delivery: Delivery::RELIABLE_ORDERED, payload },
                ] if *conn == SOLO_CONNECTION && *from == SOLO_CONNECTION && payload == b"hello"
            ),
            "{events:?}"
        );

        commands
            .send(SOLO_CONNECTION, Delivery::RELIABLE_ORDERED, b"one")
            .unwrap();
        commands
            .send(SOLO_CONNECTION, Delivery::RELIABLE_ORDERED, b"two")
            .unwrap();
        commands
            .send(SOLO_CONNECTION, Delivery::LatestState, b"stale")
            .unwrap();
        commands
            .send(SOLO_CONNECTION, Delivery::LatestState, b"fresh")
            .unwrap();
        for payload in [b"u1", b"u2"] {
            commands
                .send(SOLO_CONNECTION, Delivery::Unreliable(lane(2)), payload)
                .unwrap();
        }
        worker_tick(&mut server, &commands, &ingress, 5);
        let received = client.poll(5);
        assert_eq!(
            payloads(&received, Delivery::RELIABLE_ORDERED),
            vec![b"one".to_vec(), b"two".to_vec()]
        );
        assert_eq!(
            payloads(&received, Delivery::Unreliable(lane(2))),
            vec![b"u1".to_vec(), b"u2".to_vec()]
        );
        assert_eq!(
            payloads(&received, Delivery::LatestState),
            vec![b"fresh".to_vec()]
        );

        disconnect_by_caller(&commands, &ingress, SOLO_CONNECTION);
        worker_tick(&mut server, &commands, &ingress, 10);
        assert!(matches!(
            &ingress.drain()[..],
            [ServerEvent::Disconnected { conn, reason: DisconnectReason::Local }]
                if *conn == SOLO_CONNECTION
        ));
        assert!(
            client
                .poll(10)
                .iter()
                .any(|event| matches!(event, ClientEvent::Disconnected { .. })),
            "the peer must observe the worker-side disconnect"
        );
    }

    /// Unreliable messages past a lane's ingress allowance shed the oldest
    /// unpolled ones and the peer stays.
    #[test]
    fn worker_tick_sheds_unpolled_unreliable_ingress_and_keeps_the_peer() {
        let config = lanes(|lane| lane.unreliable_messages = 2);
        let commands = CommandQueue::new(&config, CLOSE_GRACE_MS);
        let ingress = IngressHub::new(&config);
        let (mut client, mut server) = memory_duplex();
        assert!(
            matches!(&client.poll(0)[..], [ClientEvent::Connected]),
            "the memory client is connected from the start"
        );
        for payload in [b"u1", b"u2", b"u3", b"u4"] {
            client.send(Delivery::Unreliable(lane(1)), payload).unwrap();
        }
        client.flush(0);
        worker_tick(&mut server, &commands, &ingress, 0);
        let events = ingress.drain();
        assert!(
            matches!(&events[..], [ServerEvent::Connected { conn }, ..] if *conn == SOLO_CONNECTION),
            "{events:?}"
        );
        let unreliable: Vec<_> = events[1..]
            .iter()
            .map(|event| match event {
                ServerEvent::Message {
                    delivery: Delivery::Unreliable(_),
                    payload,
                    ..
                } => payload.clone(),
                other => panic!("unexpected {other:?}"),
            })
            .collect();
        assert_eq!(unreliable, [b"u3".to_vec(), b"u4".to_vec()]);
        assert!(
            !client
                .poll(1)
                .iter()
                .any(|event| matches!(event, ClientEvent::Disconnected { .. })),
            "the peer stays"
        );
    }

    impl<T: DatagramTransport> WorkerEndpoint for ServerEndpoint<T> {
        fn poll_within(
            &mut self,
            now_ms: u64,
            holding: &dyn Fn(ConnectionId, Lane) -> InboundUsage,
        ) -> Vec<ServerEvent> {
            endpoint_poll_within(self.endpoint_mut(), now_ms, holding)
        }

        fn disconnect_by(&mut self, conn: ConnectionId, now_ms: u64, deadline_ms: u64) {
            self.endpoint_mut()
                .disconnect_by(conn.raw(), now_ms, deadline_ms);
        }
    }

    /// The memory transport delivers whole messages with no window to
    /// hold, so these tests keep within the ingress bounds. It has no close
    /// grace, so it closes at once.
    impl WorkerEndpoint for crate::MemoryServerIo {
        fn poll_within(
            &mut self,
            now_ms: u64,
            _holding: &dyn Fn(ConnectionId, Lane) -> InboundUsage,
        ) -> Vec<ServerEvent> {
            self.poll(now_ms)
        }

        fn disconnect_by(&mut self, conn: ConnectionId, now_ms: u64, _deadline_ms: u64) {
            self.disconnect(conn, now_ms);
        }
    }

    fn cid(raw: u64) -> ConnectionId {
        ConnectionId::from_raw(raw).expect("test ids are nonzero")
    }

    /// Every lane at the defaults, then changed by `edit`.
    fn lanes(edit: impl Fn(&mut crate::LaneConfig)) -> ReliableConfig {
        let mut config = ReliableConfig::DEFAULT;
        config.lanes.iter_mut().for_each(edit);
        config
    }

    /// A memory server end that admits at most `per_tick` reliable messages
    /// between two polls. Its `capacity` over-promises by one message — the
    /// report is advisory — so the worker also meets real refusals.
    struct Throttled {
        inner: crate::MemoryServerIo,
        per_tick: usize,
        admitted: usize,
    }

    impl WorkerEndpoint for Throttled {
        fn poll_within(
            &mut self,
            now_ms: u64,
            _holding: &dyn Fn(ConnectionId, Lane) -> InboundUsage,
        ) -> Vec<ServerEvent> {
            self.poll(now_ms)
        }

        fn disconnect_by(&mut self, conn: ConnectionId, now_ms: u64, _deadline_ms: u64) {
            self.disconnect(conn, now_ms);
        }
    }

    impl ServerIo for Throttled {
        fn poll(&mut self, now_ms: u64) -> Vec<ServerEvent> {
            self.admitted = 0;
            self.inner.poll(now_ms)
        }

        fn send(
            &mut self,
            conn: ConnectionId,
            delivery: Delivery,
            payload: &[u8],
        ) -> Result<(), SendError> {
            if delivery != Delivery::LatestState && self.admitted >= self.per_tick {
                return Err(SendError::WouldBlock);
            }
            self.inner.send(conn, delivery, payload)?;
            if delivery != Delivery::LatestState {
                self.admitted += 1;
            }
            Ok(())
        }

        fn capacity(&self, conn: ConnectionId, lane: Lane) -> ReliableCapacity {
            let inner = self.inner.capacity(conn, lane);
            ReliableCapacity::remaining(
                inner.messages.min(self.per_tick + 1 - self.admitted),
                inner.bytes,
            )
        }

        fn flush(&mut self, now_ms: u64) {
            self.inner.flush(now_ms);
        }

        fn disconnect(&mut self, conn: ConnectionId, now_ms: u64) {
            self.inner.disconnect(conn, now_ms);
        }

        fn stop_admission(&mut self) {
            self.inner.stop_admission();
        }
    }

    /// Defect (#267): the worker disconnecting a peer whose endpoint refuses
    /// a send, or dropping, duplicating or reordering the refused message.
    /// Oracle: the memory client's received sequence while the endpoint takes
    /// two messages per tick and refuses the third: every queued message
    /// arrives once, in order, nobody is disconnected, and the caller is
    /// refused only while its command allowance is full.
    #[test]
    fn worker_moves_messages_only_as_the_endpoint_admits_them() {
        let config = lanes(|lane| lane.outbound_messages = 50);
        let commands = CommandQueue::new(&config, CLOSE_GRACE_MS);
        let ingress = IngressHub::new(&config);
        let (mut client, server) = memory_duplex();
        let mut server = Throttled {
            inner: server,
            per_tick: 2,
            admitted: 0,
        };
        worker_tick(&mut server, &commands, &ingress, 0);
        assert!(matches!(
            &ingress.drain()[..],
            [ServerEvent::Connected { conn }] if *conn == SOLO_CONNECTION
        ));

        let message = |index: u32| index.to_le_bytes().to_vec();
        for index in 0..50 {
            commands
                .send(SOLO_CONNECTION, Delivery::RELIABLE_ORDERED, &message(index))
                .expect("within the command allowance");
        }
        assert_eq!(
            commands.send(SOLO_CONNECTION, Delivery::RELIABLE_ORDERED, &message(50)),
            Err(SendError::WouldBlock)
        );
        assert_eq!(
            commands.capacity(SOLO_CONNECTION, Lane::DEFAULT),
            ReliableCapacity::default()
        );

        let mut received = Vec::new();
        let mut next = 50;
        for tick in 1..=40 {
            worker_tick(&mut server, &commands, &ingress, tick);
            assert!(ingress.drain().is_empty(), "no lifecycle change");
            for event in client.poll(tick) {
                match event {
                    ClientEvent::Message { payload, .. } => {
                        received.push(u32::from_le_bytes(payload.try_into().unwrap()));
                    }
                    ClientEvent::Connected => {}
                    other => panic!("unexpected {other:?}"),
                }
            }
            // The worker freed exactly what the endpoint took; refill it.
            while next < 60 {
                match commands.send(SOLO_CONNECTION, Delivery::RELIABLE_ORDERED, &message(next)) {
                    Ok(()) => next += 1,
                    Err(SendError::WouldBlock) => {
                        assert_eq!(
                            commands.capacity(SOLO_CONNECTION, Lane::DEFAULT).messages,
                            0
                        );
                        break;
                    }
                    Err(error) => panic!("refused with {error:?}"),
                }
            }
        }
        assert_eq!(received, (0..60).collect::<Vec<_>>());
    }

    /// An endpoint whose connections share one ceiling: it admits
    /// `per_tick` reliable messages between two polls across every
    /// connection and lane, and records what each connection received on
    /// each lane, in order.
    struct SharedCeiling {
        per_tick: usize,
        admitted: usize,
        announced: bool,
        received: BTreeMap<(ConnectionId, Lane), Vec<u32>>,
    }

    impl WorkerEndpoint for SharedCeiling {
        fn poll_within(
            &mut self,
            now_ms: u64,
            _holding: &dyn Fn(ConnectionId, Lane) -> InboundUsage,
        ) -> Vec<ServerEvent> {
            self.poll(now_ms)
        }

        fn disconnect_by(&mut self, conn: ConnectionId, now_ms: u64, _deadline_ms: u64) {
            self.disconnect(conn, now_ms);
        }
    }

    impl ServerIo for SharedCeiling {
        fn poll(&mut self, _now_ms: u64) -> Vec<ServerEvent> {
            self.admitted = 0;
            if std::mem::replace(&mut self.announced, true) {
                return Vec::new();
            }
            let conns: BTreeSet<_> = self.received.keys().map(|&(conn, _)| conn).collect();
            conns
                .into_iter()
                .map(|conn| ServerEvent::Connected { conn })
                .collect()
        }

        fn send(
            &mut self,
            conn: ConnectionId,
            delivery: Delivery,
            payload: &[u8],
        ) -> Result<(), SendError> {
            let Delivery::Reliable(lane) = delivery else {
                return Ok(());
            };
            let received = self
                .received
                .get_mut(&(conn, lane))
                .ok_or(SendError::UnknownConnection)?;
            if self.admitted >= self.per_tick {
                return Err(SendError::WouldBlock);
            }
            self.admitted += 1;
            received.push(u32::from_le_bytes(payload.try_into().unwrap()));
            Ok(())
        }

        fn capacity(&self, conn: ConnectionId, lane: Lane) -> ReliableCapacity {
            if !self.received.contains_key(&(conn, lane)) {
                return ReliableCapacity::default();
            }
            ReliableCapacity::remaining(self.per_tick - self.admitted, usize::MAX)
        }

        fn flush(&mut self, _now_ms: u64) {}

        fn disconnect(&mut self, _conn: ConnectionId, _now_ms: u64) {}

        fn stop_admission(&mut self) {}
    }

    /// Defect (#267 review, #268): freed room under a binding shared ceiling
    /// going to the lowest connection id or lane every turn, starving a
    /// backlogged peer or lane with a higher one. Oracle: equal shares for
    /// equally backlogged streams — with two peers each keeping two lanes'
    /// command queues full and three slots per tick, every stream receives
    /// its messages in order and any two counts differ by at most one tick's
    /// worth.
    #[test]
    fn a_binding_shared_ceiling_is_shared_between_backlogged_peers_and_lanes() {
        let config = lanes(|lane| lane.outbound_messages = 16);
        let commands = CommandQueue::new(&config, CLOSE_GRACE_MS);
        let ingress = IngressHub::new(&config);
        let streams = [cid(1), cid(9)]
            .into_iter()
            .flat_map(|conn| [(conn, lane(0)), (conn, lane(2))]);
        let mut endpoint = SharedCeiling {
            per_tick: 3,
            admitted: 0,
            announced: false,
            received: streams.clone().map(|stream| (stream, Vec::new())).collect(),
        };
        let mut next: BTreeMap<_, u32> = streams.map(|stream| (stream, 0)).collect();
        for tick in 0..40 {
            worker_tick(&mut endpoint, &commands, &ingress, tick);
            // Keep every stream backlogged: refill each lane's command queue.
            for (&(conn, lane), index) in &mut next {
                while commands
                    .send(conn, Delivery::Reliable(lane), &index.to_le_bytes())
                    .is_ok()
                {
                    *index += 1;
                }
                assert_eq!(commands.capacity(conn, lane).messages, 0, "kept saturated");
            }
        }
        for (stream, got) in &endpoint.received {
            assert!(
                got.iter().zip(0..).all(|(&a, b)| a == b),
                "{stream:?} in order, once: {got:?}"
            );
        }
        let counts: Vec<_> = endpoint.received.values().map(Vec::len).collect();
        let (least, most) = (counts.iter().min().unwrap(), counts.iter().max().unwrap());
        assert!(*least > 0, "every stream made progress: {counts:?}");
        assert!(
            most - least <= endpoint.per_tick,
            "unfair split: {counts:?}"
        );
    }

    /// Defect (#269): the threaded server refusing, or never moving, a
    /// message larger than its lane's byte allowance (a cap other than the
    /// configured one, admission without the one-message rule, a worker
    /// waiting for room the endpoint never reports). Oracle: the one-message
    /// rule of netcode.md 11 — a 1 MiB message through a 64 KiB lane arrives
    /// intact.
    #[test]
    fn a_message_past_the_lane_allowance_crosses_the_worker() {
        let mut config = lanes(|lane| lane.outbound_bytes = 64 * 1024);
        config.max_message_bytes = 1 << 20;
        let commands = CommandQueue::new(&config, CLOSE_GRACE_MS);
        let ingress = IngressHub::new(&config);
        let (mut client, mut server) = crate::memory_duplex_with(&config).unwrap();
        worker_tick(&mut server, &commands, &ingress, 0);
        ingress.drain();
        let large: Vec<u8> = (0..1_u32 << 20).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            commands.send(
                SOLO_CONNECTION,
                Delivery::Reliable(lane(1)),
                &vec![0; (1 << 20) + 1]
            ),
            Err(SendError::PayloadTooLarge)
        );
        commands
            .send(SOLO_CONNECTION, Delivery::Reliable(lane(1)), &large)
            .expect("an idle lane takes one message of up to the cap");
        let mut received = Vec::new();
        for tick in 1..4 {
            worker_tick(&mut server, &commands, &ingress, tick);
            received.extend(payloads(&client.poll(tick), Delivery::Reliable(lane(1))));
        }
        assert!(received == [large], "the message crossed whole, once");
    }

    /// Client `tag`'s `len`-byte message `index`: tagged and indexed, the
    /// rest seeded bytes so a misplaced fragment cannot match.
    fn paced_message(tag: u8, index: u32, len: usize) -> Vec<u8> {
        let mut state = u64::from(index) << 8 | u64::from(tag) | 1 << 40;
        let mut payload: Vec<u8> = (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state.to_le_bytes()[0]
            })
            .collect();
        payload[0] = tag;
        payload[1..5].copy_from_slice(&index.to_le_bytes());
        payload
    }

    /// Defect: a threaded server that disconnects a healthy sender because
    /// its caller polls slowly — its ingress overflowing, or either end
    /// timing out while the caller stalls — or that loses, duplicates or reorders
    /// messages while pacing, or holds one peer back for another's full
    /// ingress. Oracle: netcode.md 11 (a receiver that polls slowly makes
    /// the sender slower, not disconnected; other connections are never
    /// affected). Over in-order and lossy seeded networks, to a server
    /// whose caller polls every 100 ms and once not at all for 3 s (longer
    /// than the 1 s timeout), one
    /// client sends 60 messages as fast as `send` admits, every third
    /// larger than the lane's 4 KiB inbound bound, and another sends five
    /// small ones 200 ms apart during the stall, one more than its lane
    /// holds, so its last waits as the newest fragment. The fast sender is
    /// refused with `WouldBlock`; nobody is disconnected; every message
    /// arrives once, in order; and the first poll after the stall finds
    /// the quiet client's first four messages, not held back by the fast
    /// client.
    #[test]
    fn a_slowly_polled_server_paces_a_fast_sender_without_disconnecting_it() {
        let in_order = SimulatedConfig {
            one_way_latency_ms: 20,
            jitter_ms: 0,
            loss_per_10k: 0,
            duplicate_per_10k: 0,
            reorder_per_10k: 0,
            ..SimulatedConfig::default()
        };
        let lossy = SimulatedConfig {
            one_way_latency_ms: 20,
            jitter_ms: 5,
            loss_per_10k: 200,
            duplicate_per_10k: 100,
            reorder_per_10k: 500,
            reorder_extra_ms: 20,
            ..SimulatedConfig::default()
        };
        for network in [in_order, lossy] {
            pace_a_fast_sender(network);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn pace_a_fast_sender(network: SimulatedConfig) {
        const TICK_MS: u64 = 2;
        const POLL_MS: u64 = 100;
        const STALL_MS: std::ops::Range<u64> = 1_000..4_000;
        const MESSAGES: u32 = 60;
        const QUIET_MESSAGES: u32 = 5;
        const QUIET_GAP_MS: u64 = 200;
        let paced = lane(1);
        let server_addr = SocketAddr::from(([10, 0, 0, 1], 7_000));
        let mut config = EndpointConfig {
            timeout_ms: 1_000,
            keepalive_ms: 100,
            ..EndpointConfig::new(*b"PCD")
        };
        let bounds = &mut config.reliable.lanes[paced.index()];
        bounds.inbound_messages = 4;
        bounds.inbound_bytes = 4 * 1024;
        bounds.outbound_bytes = 32 * 1024;
        let network = SimulatedNetwork::new(network, 0x7417).unwrap();
        let mut server =
            ServerEndpoint::new(network.transport(server_addr), config.clone(), [7; 32]).unwrap();
        let commands = CommandQueue::new(&config.reliable, config.close_grace_ms);
        let ingress = IngressHub::new(&config.reliable);
        let mut clients: Vec<_> = [(b'F', 2), (b'Q', 3)]
            .into_iter()
            .map(|(tag, host)| {
                let addr = SocketAddr::from(([10, 0, 0, host], 40_000));
                let client = ClientEndpoint::connect(
                    network.transport(addr),
                    server_addr,
                    config.clone(),
                    0,
                    u64::from(tag),
                )
                .unwrap();
                (tag, client, false)
            })
            .collect();

        let mut received: BTreeMap<u8, Vec<Vec<u8>>> = BTreeMap::new();
        let quiet_messages: Vec<_> = (0..QUIET_MESSAGES)
            .map(|index| paced_message(b'Q', index, 200))
            .collect();
        // Every third larger than the lane's inbound byte bound.
        let fast_message =
            |index| paced_message(b'F', index, [10 * 1024, 200, 200][index as usize % 3]);
        let (mut next, mut refused, mut quiet_sent) = (0, 0, 0);
        let mut now = 0;
        while received.get(&b'F').map_or(0, Vec::len) < MESSAGES as usize
            || received.get(&b'Q').map_or(0, Vec::len) < quiet_messages.len()
        {
            now += TICK_MS;
            assert!(
                now < 60_000,
                "stalled with {:?} received",
                received.values().map(Vec::len).collect::<Vec<_>>()
            );
            for (tag, client, connected) in &mut clients {
                for event in client.poll(now) {
                    match event {
                        ClientEvent::Connected => *connected = true,
                        other => panic!("client {}: {other:?} at {now}", *tag as char),
                    }
                }
            }
            let [(_, fast, fast_connected), (_, quiet, quiet_connected)] = &mut clients[..] else {
                unreachable!()
            };
            while *fast_connected && next < MESSAGES {
                match fast.send(Delivery::Reliable(paced), &fast_message(next)) {
                    Ok(()) => next += 1,
                    Err(SendError::WouldBlock) => {
                        refused += 1;
                        break;
                    }
                    Err(error) => panic!("refused with {error:?}"),
                }
            }
            if let Some(message) = quiet_messages.get(quiet_sent)
                && now == STALL_MS.start + QUIET_GAP_MS * quiet_sent as u64
            {
                assert!(*quiet_connected, "connected before the stall");
                quiet.send(Delivery::Reliable(paced), message).unwrap();
                quiet_sent += 1;
            }
            fast.flush(now);
            quiet.flush(now);
            worker_tick(&mut server, &commands, &ingress, now);

            if now % POLL_MS != 0 || STALL_MS.contains(&now) {
                continue;
            }
            for event in ingress.drain() {
                match event {
                    ServerEvent::Connected { .. } => {}
                    ServerEvent::Message {
                        delivery, payload, ..
                    } if delivery == Delivery::Reliable(paced) => {
                        received.entry(payload[0]).or_default().push(payload);
                    }
                    other => panic!("server: {other:?} at {now}"),
                }
            }
            if now == STALL_MS.end {
                assert_eq!(
                    received.get(&b'Q').map_or(0, Vec::len),
                    4,
                    "the quiet client's own room"
                );
            }
        }
        assert!(refused > 0, "the sender was never paced");
        assert_eq!(
            received[&b'F'],
            (0..MESSAGES).map(fast_message).collect::<Vec<_>>()
        );
        assert_eq!(received[&b'Q'], quiet_messages);
    }

    /// Defect: a peer's full allowance refusing another peer, or a refusal
    /// that schedules a disconnect. Oracle: per-peer bounds (netcode.md 11).
    /// Defect: an event-driven worker sleeping on a command its endpoint
    /// had no room for, when the turn's own flush made the room: nothing
    /// arrives to wake it. Oracle: netcode.md 11, the worker moves a
    /// message to its endpoint when the endpoint has room and never drops
    /// an accepted one. With one unreliable message a lane, one already in
    /// the endpoint and one queued behind it, a turn sends the first and
    /// leaves the second with the next turn due at once; that turn sends
    /// it, and the next is then the endpoint's own timer.
    #[test]
    fn a_command_the_endpoint_refused_is_due_at_the_next_turn() {
        let config = EndpointConfig {
            reliable: lanes(|lane| lane.unreliable_messages = 1),
            ..EndpointConfig::default()
        };
        let (mut server, mut client, commands, ingress, conn, mut now) = loopback(&config);
        let delivery = Delivery::Unreliable(Lane::DEFAULT);
        // Let the handshake's acknowledgements settle.
        for _ in 0..3 {
            now += 1;
            client.poll(now);
            client.flush(now);
            worker_tick(&mut server, &commands, &ingress, now);
        }
        assert!(
            next_turn_ms(server.endpoint(), &commands).is_some_and(|due| due > now),
            "idle but for its keepalive"
        );

        server.send(conn, delivery, b"first").unwrap();
        commands.send(conn, delivery, b"second").unwrap();
        now += 1;
        worker_tick(&mut server, &commands, &ingress, now);
        assert!(
            next_turn_ms(server.endpoint(), &commands).is_some_and(|due| due <= now),
            "the refused message waits for the next turn"
        );
        now += 1;
        worker_tick(&mut server, &commands, &ingress, now);
        assert!(
            next_turn_ms(server.endpoint(), &commands).is_some_and(|due| due > now),
            "nothing is left but the keepalive"
        );
        let mut received = Vec::new();
        for _ in 0..100 {
            received.extend(payloads(&client.poll(now), delivery));
            if received.len() == 2 {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(received, [b"first".to_vec(), b"second".to_vec()]);
    }

    /// A transport that records what its endpoint sends and reports, as a
    /// socket's readiness does, whether a datagram waits to be read.
    struct Watched<T> {
        inner: T,
        sent: Vec<(u64, SocketAddr, Vec<u8>)>,
        waiting: VecDeque<(Vec<u8>, SocketAddr)>,
    }

    impl<T: DatagramTransport> Watched<T> {
        fn readable(&mut self, now_ms: u64) -> bool {
            let mut buffer = [0; crate::udp::MAX_DATAGRAM_BYTES + 1];
            if self.waiting.is_empty()
                && let Ok(Some((length, source))) = self.inner.receive(&mut buffer, now_ms)
            {
                self.waiting.push_back((buffer[..length].to_vec(), source));
            }
            !self.waiting.is_empty()
        }
    }

    impl<T: DatagramTransport> DatagramTransport for Watched<T> {
        fn send(&mut self, destination: SocketAddr, payload: &[u8], now_ms: u64) -> io::Result<()> {
            self.sent.push((now_ms, destination, payload.to_vec()));
            self.inner.send(destination, payload, now_ms)
        }

        fn receive(
            &mut self,
            output: &mut [u8],
            now_ms: u64,
        ) -> io::Result<Option<(usize, SocketAddr)>> {
            if let Some((bytes, source)) = self.waiting.pop_front() {
                output[..bytes.len()].copy_from_slice(&bytes);
                return Ok(Some((bytes.len(), source)));
            }
            self.inner.receive(output, now_ms)
        }
    }

    /// What a session did, as its peers and its caller can observe it.
    #[derive(Debug, PartialEq)]
    struct Session {
        /// Every datagram the server sent, with its time.
        sent: Vec<(u64, SocketAddr, Vec<u8>)>,
        /// The server caller's events, with the poll that returned them.
        server: Vec<(u64, ServerEvent)>,
        /// Each client's events, with the poll that returned them.
        clients: Vec<(u64, u8, ClientEvent)>,
        /// The server endpoint's peer count at each turn that changed it.
        peers: Vec<(u64, usize)>,
        /// Worker turns taken while only keepalives were due.
        idle_turns: usize,
        turns: usize,
    }

    const SESSION_IDLE_MS: std::ops::Range<u64> = 2_100..2_900;
    const SESSION_KEEPALIVE_MS: u64 = 200;
    /// When the session's caller disconnects the client that fell silent.
    const CLOSE_SILENT_MS: u64 = 3_712;
    /// Not a multiple of the keepalive interval, so no keepalive falls on
    /// the grace deadline.
    const SESSION_CLOSE_GRACE_MS: u64 = 1_030;

    /// Runs one scripted session over a lossy seeded network, the worker
    /// taking a turn every millisecond, or, `event_driven`, only when a
    /// datagram waits, the caller has queued a command, or
    /// [`next_turn_ms`] is due.
    ///
    /// Three clients connect. Until 1.5 s the server and client `A`
    /// exchange latest state, small reliable and unreliable messages, one
    /// message of many fragments each way (at two datagrams a flush, so
    /// every flush leaves work for the next), and a burst the server's lane
    /// cannot hold (so commands wait in the worker). Then nothing is sent
    /// until 3 s but keepalives. Client `B` falls silent at 1 s and is
    /// timed out meanwhile. From 3 s the server's caller stops polling for 600 ms
    /// while `A` sends past the lane's ingress room, so its fragments are
    /// held. Client `C` falls silent at 3 s; at 3.7 s the caller sends it a
    /// message and disconnects it, a close that runs to its grace deadline.
    /// At 4.2 s the caller queues three messages and disconnects `A`.
    #[allow(clippy::too_many_lines)]
    fn scripted_session(event_driven: bool) -> Session {
        const CALLER_MS: u64 = 16;
        const STALL_MS: std::ops::Range<u64> = 3_000..3_600;
        const DISCONNECT_MS: u64 = 4_208;
        let server_addr = SocketAddr::from(([10, 0, 0, 1], 7_000));
        let mut config = EndpointConfig {
            timeout_ms: 1_500,
            keepalive_ms: SESSION_KEEPALIVE_MS,
            close_grace_ms: SESSION_CLOSE_GRACE_MS,
            max_packets_per_peer_flush: 2,
            ..EndpointConfig::new(*b"EVT")
        };
        let bounds = &mut config.reliable.lanes[1];
        bounds.inbound_messages = 4;
        bounds.outbound_messages = 4;
        let network = SimulatedNetwork::new(
            SimulatedConfig {
                one_way_latency_ms: 20,
                jitter_ms: 5,
                loss_per_10k: 500,
                duplicate_per_10k: 100,
                reorder_per_10k: 500,
                reorder_extra_ms: 20,
                ..SimulatedConfig::default()
            },
            0xE7E7,
        )
        .unwrap();
        let watched = Watched {
            inner: network.transport(server_addr),
            sent: Vec::new(),
            waiting: VecDeque::new(),
        };
        let mut server = ServerEndpoint::new(watched, config.clone(), [9; 32]).unwrap();
        let commands = CommandQueue::new(&config.reliable, config.close_grace_ms);
        let ingress = IngressHub::new(&config.reliable);
        // Each client's tag, host, phase in the caller's interval, and when
        // it falls silent.
        let mut clients: Vec<_> = [
            (b'A', 2, 5, u64::MAX),
            (b'B', 3, 9, 1_000),
            (b'C', 4, 13, 3_000),
        ]
        .into_iter()
        .map(|(tag, host, phase, silent_from)| {
            let addr = SocketAddr::from(([10, 0, 0, host], 40_000));
            let client = ClientEndpoint::connect(
                network.transport(addr),
                server_addr,
                config.clone(),
                0,
                u64::from(tag),
            )
            .unwrap();
            (tag, phase, silent_from, client)
        })
        .collect();

        let mut session = Session {
            sent: Vec::new(),
            server: Vec::new(),
            clients: Vec::new(),
            peers: Vec::new(),
            idle_turns: 0,
            turns: 0,
        };
        // What each side has still to hand its transport, in order.
        let mut from_server: VecDeque<(Delivery, Vec<u8>)> = VecDeque::new();
        let mut from_client: VecDeque<(Delivery, Vec<u8>)> = VecDeque::new();
        let (mut conn_a, mut conn_c) = (None, None);
        let mut client_connected = false;
        let mut woken = false;
        let mut deadline_ms = Some(0);
        let mut peer_count = 0;
        for now in 0..6_000_u64 {
            let tick = u32::try_from(now / CALLER_MS).unwrap();
            for (tag, phase, silent_from, client) in &mut clients {
                if now % CALLER_MS != *phase || now >= *silent_from {
                    continue;
                }
                for event in client.poll(now) {
                    client_connected |= *tag == b'A' && event == ClientEvent::Connected;
                    session.clients.push((now, *tag, event));
                }
                if *tag == b'A' && client_connected {
                    if now < 1_500 {
                        from_client
                            .push_back((Delivery::LatestState, paced_message(b'l', tick, 8)));
                        if tick % 3 == 0 {
                            from_client.push_back((
                                Delivery::RELIABLE_ORDERED,
                                paced_message(b'r', tick, 40),
                            ));
                        }
                    }
                    if now / CALLER_MS == 700 / CALLER_MS {
                        from_client.push_back((
                            Delivery::Reliable(lane(3)),
                            paced_message(b'b', 0, 30_000),
                        ));
                    }
                    if STALL_MS.contains(&now) {
                        from_client.push_back((
                            Delivery::Reliable(lane(1)),
                            paced_message(b'h', tick, 60),
                        ));
                    }
                    while let Some((delivery, payload)) = from_client.front() {
                        match client.send(*delivery, payload) {
                            Ok(()) => from_client.pop_front(),
                            Err(SendError::WouldBlock) => break,
                            Err(error) => panic!("client refused with {error:?} at {now}"),
                        };
                    }
                }
                client.flush(now);
            }

            if now % CALLER_MS == 0 && !STALL_MS.contains(&now) {
                for event in ingress.drain() {
                    if let ServerEvent::Connected { conn } = event {
                        match server.endpoint().peer_addr(conn.raw()) {
                            Some(SocketAddr::V4(addr)) if addr.ip().octets()[3] == 2 => {
                                conn_a = Some(conn);
                            }
                            Some(SocketAddr::V4(addr)) if addr.ip().octets()[3] == 4 => {
                                conn_c = Some(conn);
                            }
                            _ => {}
                        }
                    }
                    session.server.push((now, event));
                }
            }
            if now == CLOSE_SILENT_MS {
                let conn = conn_c.expect("C connected");
                commands
                    .send(conn, Delivery::RELIABLE_ORDERED, b"never taken")
                    .unwrap();
                disconnect_by_caller(&commands, &ingress, conn);
                woken = true;
            }
            if now % CALLER_MS == 0
                && let Some(conn) = conn_a
                && now <= DISCONNECT_MS
            {
                if now < 1_500 {
                    from_server.push_back((Delivery::LatestState, paced_message(b'L', tick, 8)));
                    if tick % 4 == 0 {
                        from_server
                            .push_back((Delivery::RELIABLE_ORDERED, paced_message(b'R', tick, 40)));
                    }
                    if tick % 5 == 0 {
                        from_server.push_back((
                            Delivery::Unreliable(lane(0)),
                            paced_message(b'U', tick, 40),
                        ));
                    }
                }
                if now / CALLER_MS == 600 / CALLER_MS {
                    from_server
                        .push_back((Delivery::Reliable(lane(2)), paced_message(b'B', 0, 20_000)));
                }
                if now / CALLER_MS == 1_000 / CALLER_MS {
                    from_server.extend((0..12).map(|index| {
                        (Delivery::Reliable(lane(1)), paced_message(b'Q', index, 60))
                    }));
                }
                if now == DISCONNECT_MS {
                    from_server.extend(
                        (0..3).map(|index| {
                            (Delivery::RELIABLE_ORDERED, paced_message(b'Z', index, 60))
                        }),
                    );
                }
                while let Some((delivery, payload)) = from_server.front() {
                    match commands.send(conn, *delivery, payload) {
                        Ok(()) => from_server.pop_front(),
                        Err(SendError::WouldBlock) => break,
                        Err(error) => panic!("server refused with {error:?} at {now}"),
                    };
                    woken = true;
                }
                if now == DISCONNECT_MS {
                    assert!(from_server.is_empty(), "the last messages were admitted");
                    disconnect_by_caller(&commands, &ingress, conn);
                    woken = true;
                }
            }

            let readable = server.endpoint_mut().transport_mut().readable(now);
            if event_driven && !woken && !readable && deadline_ms.is_none_or(|due| now < due) {
                continue;
            }
            woken = false;
            worker_tick(&mut server, &commands, &ingress, now);
            deadline_ms = next_turn_ms(server.endpoint(), &commands);
            session.turns += 1;
            session.idle_turns += usize::from(SESSION_IDLE_MS.contains(&now));
            if server.endpoint().peer_count() != peer_count {
                peer_count = server.endpoint().peer_count();
                session.peers.push((now, peer_count));
            }
        }
        session.sent = std::mem::take(&mut server.endpoint_mut().transport_mut().sent);
        session
    }

    /// Defect: an event-driven worker that sleeps past something the
    /// endpoint does on its own clock (a retransmission, an
    /// acknowledgement's repeat, a keepalive, a held message's release, a
    /// timeout, a close, work a flush left for the next, a command its
    /// endpoint had no room for), so a peer waits for the next datagram or
    /// command instead; or one that does not sleep at all. Oracle: the
    /// worker that takes a turn every millisecond, which misses nothing by
    /// construction. The event-driven worker's session is identical to it,
    /// datagram for datagram and millisecond for millisecond, and so are
    /// both callers' events, the silent client's timeout and the grace
    /// deadline of the close that cannot drain (netcode.md 11:
    /// `close_grace_ms` after the disconnect) included; and while only
    /// keepalives are due it takes at most ten turns per keepalive interval
    /// (its own keepalive to each of three clients and two clients' to it,
    /// doubled for duplicated and reordered datagrams) where the reference
    /// takes one a millisecond.
    #[test]
    fn an_event_driven_worker_matches_one_that_turns_every_millisecond() {
        let reference = scripted_session(false);
        let event_driven = scripted_session(true);
        assert_eq!(reference.turns, 6_000);

        // The script reached what it means to cover.
        let from_a = |wanted: Delivery| {
            reference
                .server
                .iter()
                .filter(|(_, event)| {
                    matches!(event, ServerEvent::Message { delivery, .. } if *delivery == wanted)
                })
                .count()
        };
        assert_eq!(from_a(Delivery::Reliable(lane(3))), 1, "the long message");
        assert!(from_a(Delivery::Reliable(lane(1))) > 4, "past a held lane");
        let to_a: Vec<_> = reference
            .clients
            .iter()
            .filter(|(_, tag, _)| *tag == b'A')
            .map(|(_, _, event)| event)
            .collect();
        for (wanted, count) in [(lane(2), 1), (lane(1), 12)] {
            assert_eq!(
                to_a.iter()
                    .filter(|event| matches!(
                        event,
                        ClientEvent::Message { delivery, .. } if *delivery == Delivery::Reliable(wanted)
                    ))
                    .count(),
                count
            );
        }
        assert!(matches!(
            to_a[to_a.len() - 4..],
            [
                ClientEvent::Message { .. },
                ClientEvent::Message { .. },
                ClientEvent::Message { .. },
                ClientEvent::Disconnected {
                    reason: DisconnectReason::Peer
                }
            ]
        ));
        assert!(
            reference.server.iter().any(|(_, event)| matches!(
                event,
                ServerEvent::Disconnected {
                    reason: DisconnectReason::TimedOut,
                    ..
                }
            )),
            "the silent client timed out"
        );
        assert_eq!(
            reference.peers.last(),
            Some(&(CLOSE_SILENT_MS + SESSION_CLOSE_GRACE_MS, 0)),
            "the close that cannot drain ends at its grace deadline, last"
        );

        assert_eq!(event_driven.sent, reference.sent);
        assert_eq!(event_driven.server, reference.server);
        assert_eq!(event_driven.clients, reference.clients);
        assert_eq!(event_driven.peers, reference.peers);
        let intervals = usize::try_from(
            (SESSION_IDLE_MS.end - SESSION_IDLE_MS.start).div_ceil(SESSION_KEEPALIVE_MS),
        )
        .unwrap();
        assert!(
            event_driven.idle_turns <= 10 * intervals,
            "{} turns while idle",
            event_driven.idle_turns
        );
    }

    #[test]
    fn a_full_command_allowance_refuses_only_its_own_peer_and_lane() {
        let config = lanes(|lane| {
            lane.outbound_messages = 1;
            lane.unreliable_messages = 1;
        });
        let queue = CommandQueue::new(&config, CLOSE_GRACE_MS);
        let noisy = cid(7);
        let healthy = cid(8);
        queue.connected(noisy);
        queue.connected(healthy);
        queue
            .send(noisy, Delivery::RELIABLE_ORDERED, b"first")
            .unwrap();
        assert_eq!(
            queue.send(noisy, Delivery::RELIABLE_ORDERED, b"refused"),
            Err(SendError::WouldBlock)
        );
        queue
            .send(healthy, Delivery::RELIABLE_ORDERED, b"healthy")
            .unwrap();
        queue
            .send(noisy, Delivery::Reliable(lane(1)), b"another lane")
            .expect("a full lane leaves the peer's other lanes admitting");
        queue
            .send(noisy, Delivery::Unreliable(lane(0)), b"unreliable")
            .expect("the unreliable queue is separate");
        assert_eq!(
            queue.send(
                noisy,
                Delivery::Unreliable(lane(0)),
                &[0; crate::MAX_UNRELIABLE_BYTES + 1]
            ),
            Err(SendError::PayloadTooLarge)
        );
        assert_eq!(
            queue.send(noisy, Delivery::Unreliable(lane(0)), b"full"),
            Err(SendError::WouldBlock)
        );
        let state = queue.lock();
        assert!(state.disconnects.is_empty());
        assert!(state.live.contains(&noisy) && state.live.contains(&healthy));
        drop(state);

        // The byte allowance is exact: the lane admits up to its bound.
        let bound = crate::DEFAULT_RELIABLE_MESSAGE_BYTES;
        let queue = CommandQueue::new(&lanes(|lane| lane.outbound_bytes = bound), CLOSE_GRACE_MS);
        queue.connected(noisy);
        queue
            .send(noisy, Delivery::RELIABLE_ORDERED, &vec![0; bound - 4])
            .unwrap();
        assert_eq!(queue.capacity(noisy, Lane::DEFAULT).bytes, 4);
        assert_eq!(
            queue.send(noisy, Delivery::RELIABLE_ORDERED, &[0; 5]),
            Err(SendError::WouldBlock)
        );
        queue
            .send(noisy, Delivery::RELIABLE_ORDERED, &[0; 4])
            .unwrap();
    }

    /// Defect: commands accepted for a connection the worker never
    /// announced, or kept after it ended. Oracle: `ServerIo::send` and
    /// `capacity` contracts for unknown connections.
    #[test]
    fn unknown_and_ended_connections_are_refused() {
        let queue = CommandQueue::new(&ReliableConfig::DEFAULT, CLOSE_GRACE_MS);
        let peer = cid(3);
        assert_eq!(
            queue.send(peer, Delivery::RELIABLE_ORDERED, b"early"),
            Err(SendError::UnknownConnection)
        );
        assert_eq!(
            queue.capacity(peer, Lane::DEFAULT),
            ReliableCapacity::default()
        );
        queue.connected(peer);
        queue
            .send(peer, Delivery::RELIABLE_ORDERED, b"queued")
            .unwrap();
        assert!(queue.capacity(peer, Lane::DEFAULT).messages > 0);
        queue.ended(peer);
        assert_eq!(
            queue.send(peer, Delivery::RELIABLE_ORDERED, b"late"),
            Err(SendError::UnknownConnection)
        );
        assert_eq!(
            queue.capacity(peer, Lane::DEFAULT),
            ReliableCapacity::default()
        );
        assert!(
            queue.lock().peers.is_empty(),
            "queued commands went with it"
        );
    }

    /// A real loopback server driven turn by turn, a client connected to
    /// it, and the connection; `now` is the last turn's time.
    fn loopback(
        config: &EndpointConfig,
    ) -> (
        UdpServer,
        super::super::UdpClient,
        CommandQueue,
        IngressHub,
        ConnectionId,
        u64,
    ) {
        let mut server = UdpServer::bind_with_key(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            config.clone(),
            [17; 32],
        )
        .unwrap();
        let commands = CommandQueue::new(&config.reliable, config.close_grace_ms);
        let ingress = IngressHub::new(&config.reliable);
        let mut client = super::super::UdpClient::connect_with_nonce(
            server.local_addr().unwrap(),
            config.clone(),
            0,
            29,
        )
        .unwrap();
        for now in 1..1_000 {
            client.poll(now);
            client.flush(now);
            worker_tick(&mut server, &commands, &ingress, now);
            if let Some(ServerEvent::Connected { conn }) = ingress.drain().first() {
                return (server, client, commands, ingress, *conn, now);
            }
        }
        panic!("the loopback handshake never completed");
    }

    /// Defect (#289): a caller's disconnect discarding reliable messages
    /// `send` accepted before it. Oracle: netcode.md 10 (the sending side
    /// never drops an accepted message while the connection lives) and the
    /// endpoint's graceful close, which delivers what it holds before
    /// closing. Over real loopback sockets, with two messages per lane in
    /// the endpoint and two more waiting for room in the command queue when
    /// the caller disconnects, the client receives all four, in order, then
    /// `Disconnected`.
    #[test]
    fn a_disconnect_delivers_the_reliable_messages_accepted_before_it() {
        let config = EndpointConfig {
            reliable: lanes(|lane| lane.outbound_messages = 2),
            ..EndpointConfig::default()
        };
        let (mut server, mut client, commands, ingress, conn, mut now) = loopback(&config);
        let sent: Vec<_> = (0..4_u8).map(|index| vec![index; 4]).collect();
        for message in &sent[..2] {
            commands
                .send(conn, Delivery::RELIABLE_ORDERED, message)
                .unwrap();
        }
        now += 1;
        worker_tick(&mut server, &commands, &ingress, now);
        for message in &sent[2..] {
            commands
                .send(conn, Delivery::RELIABLE_ORDERED, message)
                .unwrap();
        }
        disconnect_by_caller(&commands, &ingress, conn);

        let mut received = Vec::new();
        loop {
            now += 1;
            assert!(now < 2_000, "never disconnected; received {received:?}");
            worker_tick(&mut server, &commands, &ingress, now);
            let events = client.poll(now);
            client.flush(now);
            for event in events {
                match event {
                    ClientEvent::Message { payload, .. } => received.push(payload),
                    ClientEvent::Connected => {}
                    ClientEvent::Disconnected { .. } => {
                        assert_eq!(received, sent);
                        return;
                    }
                    other => panic!("unexpected {other:?}"),
                }
            }
        }
    }

    /// Defect: a disconnect whose queued messages wait for room that never
    /// comes keeping the connection past its close grace, or restarting the
    /// grace once they move. Oracle: the endpoint's close deadline,
    /// `close_grace_ms` after the disconnect. With a client that never
    /// acknowledges, so two messages wait in the command queue behind two
    /// unacknowledged ones, the server endpoint still holds the peer just
    /// before the grace ends and has closed it when it does.
    #[test]
    fn a_disconnect_that_cannot_drain_closes_at_its_grace_deadline() {
        let config = EndpointConfig {
            reliable: lanes(|lane| lane.outbound_messages = 2),
            close_grace_ms: 300,
            ..EndpointConfig::default()
        };
        let (mut server, _silent, commands, ingress, conn, mut now) = loopback(&config);
        for index in 0..4_u8 {
            if index == 2 {
                now += 1;
                worker_tick(&mut server, &commands, &ingress, now);
            }
            commands
                .send(conn, Delivery::RELIABLE_ORDERED, &[index])
                .unwrap();
        }
        disconnect_by_caller(&commands, &ingress, conn);
        let begun = now + 1;
        for tick in begun..begun + config.close_grace_ms {
            worker_tick(&mut server, &commands, &ingress, tick);
        }
        assert_eq!(server.endpoint_mut().peer_count(), 1, "closed early");
        worker_tick(
            &mut server,
            &commands,
            &ingress,
            begun + config.close_grace_ms,
        );
        assert_eq!(server.endpoint_mut().peer_count(), 0);
    }

    /// An endpoint that reports each turn's scripted events and accepts
    /// every command.
    struct Scripted {
        turns: VecDeque<Vec<ServerEvent>>,
    }

    impl WorkerEndpoint for Scripted {
        fn poll_within(
            &mut self,
            now_ms: u64,
            _holding: &dyn Fn(ConnectionId, Lane) -> InboundUsage,
        ) -> Vec<ServerEvent> {
            self.poll(now_ms)
        }

        fn disconnect_by(&mut self, conn: ConnectionId, now_ms: u64, _deadline_ms: u64) {
            self.disconnect(conn, now_ms);
        }
    }

    impl ServerIo for Scripted {
        fn poll(&mut self, _now_ms: u64) -> Vec<ServerEvent> {
            self.turns.pop_front().unwrap_or_default()
        }

        fn send(&mut self, _: ConnectionId, _: Delivery, _: &[u8]) -> Result<(), SendError> {
            Ok(())
        }

        fn capacity(&self, _: ConnectionId, _: Lane) -> ReliableCapacity {
            ReliableCapacity::remaining(1, usize::MAX)
        }

        fn flush(&mut self, _now_ms: u64) {}

        fn disconnect(&mut self, _conn: ConnectionId, _now_ms: u64) {}

        fn stop_admission(&mut self) {}
    }

    /// Defect (#309): the threaded server reporting the endpoint's end of a
    /// connection the caller had already disconnected while it was open,
    /// because the worker polled the endpoint before taking the caller's
    /// disconnect. Oracle: the `disconnect` rule of netcode.md 2: a
    /// connection still open when the caller disconnects reports exactly
    /// one `Local`, whatever the peer does afterwards. The caller
    /// disconnects; the endpoint's next poll reports the peer gone; the
    /// caller sees one `Local`.
    #[test]
    fn a_peer_end_after_the_callers_disconnect_is_reported_local_once() {
        let conn = cid(4);
        let commands = CommandQueue::new(&ReliableConfig::DEFAULT, CLOSE_GRACE_MS);
        let ingress = IngressHub::new(&ReliableConfig::DEFAULT);
        let mut endpoint = Scripted {
            turns: VecDeque::from([
                vec![ServerEvent::Connected { conn }],
                vec![ServerEvent::Disconnected {
                    conn,
                    reason: DisconnectReason::Peer,
                }],
            ]),
        };
        worker_tick(&mut endpoint, &commands, &ingress, 0);
        assert_eq!(ingress.drain(), [ServerEvent::Connected { conn }]);
        disconnect_by_caller(&commands, &ingress, conn);
        for now in 1..4 {
            worker_tick(&mut endpoint, &commands, &ingress, now);
        }
        assert_eq!(
            ingress.drain(),
            [ServerEvent::Disconnected {
                conn,
                reason: DisconnectReason::Local,
            }]
        );
    }

    /// Defect (#309): the threaded server reporting a connection both ends
    /// close in the same tick twice (the worker's `Local` and the
    /// endpoint's own), or as `Peer`. Oracle: the `disconnect` rule of
    /// netcode.md 2: exactly one `Disconnected`, with reason `Local`, on
    /// each end. Over real loopback sockets both ends queue a reliable
    /// message and disconnect in the same tick; over the next three
    /// seconds each reports only `Local`.
    #[test]
    fn a_connection_both_ends_close_at_once_reports_local_on_each() {
        let config = EndpointConfig::default();
        let (mut server, mut client, commands, ingress, conn, mut now) = loopback(&config);
        while !client.poll(now).contains(&ClientEvent::Connected) {
            now += 1;
            assert!(now < 1_000, "the client never connected");
            worker_tick(&mut server, &commands, &ingress, now);
        }
        commands
            .send(conn, Delivery::RELIABLE_ORDERED, b"server's last")
            .unwrap();
        client
            .send(Delivery::RELIABLE_ORDERED, b"client's last")
            .unwrap();
        disconnect_by_caller(&commands, &ingress, conn);
        client.disconnect(now);
        let (mut server_events, mut client_events) = (Vec::new(), Vec::new());
        for _ in 0..3_000 {
            now += 1;
            worker_tick(&mut server, &commands, &ingress, now);
            server_events.extend(ingress.drain());
            client_events.extend(client.poll(now));
            client.flush(now);
        }
        assert_eq!(
            server_events,
            [ServerEvent::Disconnected {
                conn,
                reason: DisconnectReason::Local,
            }]
        );
        assert_eq!(
            client_events,
            [ClientEvent::Disconnected {
                reason: DisconnectReason::Local,
            }]
        );
    }

    /// Defect (#438): the threaded server discarding the reliable messages
    /// it acknowledged from a peer that then closed, reporting only
    /// `Disconnected { Peer }` to a caller that polls after the close.
    /// Oracle: the caller-polled endpoint
    /// (`client_reliable_data_drains_before_udp_disconnect`) and netcode.md
    /// 10, under which an acknowledged reliable message is delivered. Over
    /// real loopback sockets the client sends a reliable goodbye and
    /// disconnects; its graceful close completes, which needs the server's
    /// acknowledgement, before the caller first polls; that poll returns
    /// the goodbye, then `Disconnected { Peer }`.
    #[test]
    fn a_peer_close_delivers_its_last_reliable_message_before_the_end() {
        let config = EndpointConfig::default();
        let (mut server, mut client, commands, ingress, conn, mut now) = loopback(&config);
        while !client.poll(now).contains(&ClientEvent::Connected) {
            now += 1;
            assert!(now < 1_000, "the client never connected");
            worker_tick(&mut server, &commands, &ingress, now);
        }
        client.send(Delivery::RELIABLE_ORDERED, b"goodbye").unwrap();
        client.disconnect(now);
        for _ in 0..500 {
            now += 1;
            client.poll(now);
            client.flush(now);
            worker_tick(&mut server, &commands, &ingress, now);
        }
        assert_eq!(
            server.endpoint_mut().peer_count(),
            0,
            "the close never completed"
        );
        assert_eq!(
            ingress.drain(),
            [
                ServerEvent::Message {
                    conn,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: b"goodbye".to_vec(),
                },
                ServerEvent::Disconnected {
                    conn,
                    reason: DisconnectReason::Peer,
                },
            ]
        );
    }

    /// Defect (#438): a peer's end reported while messages it delivered
    /// before ending still wait past one poll's per-peer limit. Oracle:
    /// reliable delivery is exact and in order (netcode.md 10), and nothing
    /// about a connection follows its `Disconnected`. A peer delivers one
    /// message more than a poll returns, then ends; the first poll returns
    /// the limit and no end, the second the last message and then the end.
    #[test]
    fn a_peer_end_waits_for_every_message_delivered_before_it() {
        let conn = cid(5);
        let commands = CommandQueue::new(&ReliableConfig::DEFAULT, CLOSE_GRACE_MS);
        let ingress = IngressHub::new(&ReliableConfig::DEFAULT);
        let count = LANE_MESSAGES_PER_PEER_PER_POLL + 1;
        let mut turn = vec![ServerEvent::Connected { conn }];
        turn.extend((0..count).map(|index| ServerEvent::Message {
            conn,
            delivery: Delivery::RELIABLE_ORDERED,
            payload: vec![u8::try_from(index).unwrap()],
        }));
        turn.push(ServerEvent::Disconnected {
            conn,
            reason: DisconnectReason::Peer,
        });
        let mut endpoint = Scripted {
            turns: VecDeque::from([turn]),
        };
        worker_tick(&mut endpoint, &commands, &ingress, 0);
        let first = ingress.drain();
        assert_eq!(
            first.len(),
            1 + LANE_MESSAGES_PER_PEER_PER_POLL,
            "{first:?}"
        );
        assert!(
            !first
                .iter()
                .any(|event| matches!(event, ServerEvent::Disconnected { .. })),
            "{first:?}"
        );
        assert_eq!(
            ingress.drain(),
            [
                ServerEvent::Message {
                    conn,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: vec![u8::try_from(count - 1).unwrap()],
                },
                ServerEvent::Disconnected {
                    conn,
                    reason: DisconnectReason::Peer,
                },
            ]
        );
        assert_eq!(ingress.drain(), []);
    }

    /// Defect (#438): a caller disconnect that lands after the worker has
    /// recorded a peer's end, but before the caller polls, discarding the
    /// messages the peer delivered and reporting `Local`. Oracle: netcode.md
    /// 2: a connection already ended, its end queued though not yet polled,
    /// reports that end, after the messages it delivered before ending. A
    /// peer delivers a message and ends; the caller disconnects before
    /// polling; the poll returns the message, then `Disconnected { Peer }`.
    #[test]
    fn a_callers_disconnect_after_an_unpolled_peer_end_keeps_that_end() {
        let conn = cid(6);
        let commands = CommandQueue::new(&ReliableConfig::DEFAULT, CLOSE_GRACE_MS);
        let ingress = IngressHub::new(&ReliableConfig::DEFAULT);
        let mut endpoint = Scripted {
            turns: VecDeque::from([vec![
                ServerEvent::Connected { conn },
                ServerEvent::Message {
                    conn,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: b"last".to_vec(),
                },
                ServerEvent::Disconnected {
                    conn,
                    reason: DisconnectReason::Peer,
                },
            ]]),
        };
        worker_tick(&mut endpoint, &commands, &ingress, 0);
        disconnect_by_caller(&commands, &ingress, conn);
        worker_tick(&mut endpoint, &commands, &ingress, 1);
        assert_eq!(
            ingress.drain(),
            [
                ServerEvent::Connected { conn },
                ServerEvent::Message {
                    conn,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: b"last".to_vec(),
                },
                ServerEvent::Disconnected {
                    conn,
                    reason: DisconnectReason::Peer,
                },
            ]
        );
        assert_eq!(ingress.drain(), []);
    }

    #[test]
    fn ingress_coalesces_latest_state_per_peer() {
        let hub = IngressHub::new(&ReliableConfig::DEFAULT);
        let peer = cid(3);
        hub.connected(peer);
        assert_eq!(
            hub.message(peer, Delivery::LatestState, b"old".to_vec()),
            Ok(())
        );
        assert_eq!(
            hub.message(peer, Delivery::LatestState, b"new".to_vec()),
            Ok(())
        );

        let events = hub.drain();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, ServerEvent::Message { .. }))
                .count(),
            1
        );
        assert!(events.iter().any(|event| matches!(
            event,
            ServerEvent::Message {
                conn,
                delivery: Delivery::LatestState,
                payload,
            } if *conn == peer && payload == b"new"
        )));
    }

    /// Defect (design §12 review): an unpolled receiver closing the peer for
    /// unreliable traffic, dropping the newest instead of the oldest, or
    /// letting the queue's byte count drift as it sheds. Oracle: the
    /// UDP-socket rule — past either bound, the oldest unpolled unreliable
    /// messages go and the newest that fit arrive in order.
    #[test]
    fn ingress_sheds_the_oldest_unreliable_messages_and_keeps_the_peer() {
        let peer = cid(6);
        let unreliable = |hub: &IngressHub| -> Vec<Vec<u8>> {
            hub.drain()
                .into_iter()
                .filter_map(|event| match event {
                    ServerEvent::Message {
                        delivery: Delivery::Unreliable(_),
                        payload,
                        ..
                    } => Some(payload),
                    _ => None,
                })
                .collect()
        };

        let hub = IngressHub::new(&lanes(|lane| lane.unreliable_messages = 3));
        hub.connected(peer);
        for index in 0..7u8 {
            assert_eq!(
                hub.message(peer, Delivery::Unreliable(lane(2)), vec![index]),
                Ok(())
            );
        }
        assert_eq!(unreliable(&hub), [vec![4], vec![5], vec![6]]);

        let hub = IngressHub::new(&lanes(|lane| {
            lane.unreliable_bytes = crate::MAX_UNRELIABLE_BYTES;
        }));
        hub.connected(peer);
        for index in 0..5u8 {
            assert_eq!(
                hub.message(peer, Delivery::Unreliable(lane(2)), vec![index; 500]),
                Ok(())
            );
        }
        // Two 500-byte messages fit 1,168 bytes; the queue's count recovers.
        assert_eq!(unreliable(&hub), [vec![3; 500], vec![4; 500]]);
        assert_eq!(
            hub.message(peer, Delivery::Unreliable(lane(2)), vec![9; 1_168]),
            Ok(())
        );
        assert_eq!(unreliable(&hub), [vec![9; 1_168]]);
        assert_eq!(
            hub.message(peer, Delivery::Unreliable(lane(2)), vec![0; 1_169]),
            Err(DisconnectReason::ProtocolViolation)
        );
    }
}
