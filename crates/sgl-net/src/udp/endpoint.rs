use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::net::SocketAddr;

use super::cookie::{ChallengeLimiter, ConfirmReplayCache, CookieKey};
use super::packet::{self, Acks, Item, Kind, Nonces, Parsed};
use super::peer::{CloseGrace, Handshake, Outgoing, Peer};
use super::reliable::MAX_RTO_MS;
use super::transport::{DatagramTransport, retryable};
use crate::lanes::InboundUsage;
use crate::{
    DEFAULT_LANE_INBOUND_BYTES, DEFAULT_LANE_INBOUND_MESSAGES, DEFAULT_LANE_OUTBOUND_BYTES,
    DEFAULT_LANE_OUTBOUND_MESSAGES, Delivery, DenyReason, DisconnectReason, Lane, RELIABLE_LANES,
    ReliableCapacity, ReliableConfig, SendError,
};

const MAX_CONFIG_PEERS: usize = 256;
const MAX_CONFIG_DATAGRAMS_PER_POLL: usize = 4_096;
const MAX_CONFIG_PACKETS_PER_PEER_FLUSH: usize = 128;
const MAX_CONFIG_CHALLENGES_PER_POLL: usize = 256;
const MAX_CONFIG_PREFIX_BURST: u16 = 64;
const MAX_CONFIG_INTERVAL_MS: u64 = 120_000;
const MAX_CONFIG_CLOSE_RETRANSMITS: u8 = 8;
const MAX_GLOBAL_RELIABLE_MESSAGES: usize = 1 << 20;
const MAX_GLOBAL_RELIABLE_BYTES: usize = 1 << 30;
const DEFAULT_PEERS: usize = 24;
const DEFAULT_LANES: usize = DEFAULT_PEERS * RELIABLE_LANES;
/// Confirms a client sends for one cookie before it asks for another. One
/// that goes unanswered this long was lost or outlived its cookie (valid 5
/// to 10 s after issue), which the server then drops; asking again costs
/// one request, answered by an accept when the server already holds the
/// connection or a fresh challenge otherwise.
const CONFIRMS_PER_COOKIE: u32 = 4;
/// Copies of each disconnect sent, so one lost datagram does not leave the
/// remote holding the connection until `timeout_ms`; netcode.io sends its
/// disconnect redundantly too (`NETCODE_NUM_DISCONNECT_PACKETS`).
const DISCONNECT_SENDS: usize = 3;

#[derive(Debug, Clone)]
pub struct EndpointConfig {
    /// Three-byte datagram magic supplied by the game.
    pub magic: [u8; 3],
    pub max_peers: usize,
    /// How long a connected peer may go unheard before it is closed with
    /// `TimedOut`. An unacknowledged fragment is resent, with backoff, for
    /// as long as the peer is heard, unless its lane acknowledges nothing
    /// for `2 * (timeout_ms + 1 s)` from its first send: after any silence
    /// shorter than this, the peer has more than `timeout_ms + 2 s` to
    /// take it.
    pub timeout_ms: u64,
    pub keepalive_ms: u64,
    pub handshake_retry_ms: u64,
    pub max_datagrams_per_poll: usize,
    /// Datagrams sent to one peer per flush, each packing as many items as
    /// fit.
    pub max_packets_per_peer_flush: usize,
    pub challenge_responses_per_poll: usize,
    /// Connect requests from one source prefix (IPv4 /24, IPv6 /64)
    /// answered at once.
    pub challenge_prefix_burst: u16,
    /// How long a prefix below its burst waits for each further answer,
    /// from when the last became due.
    pub challenge_prefix_refill_ms: u64,
    /// Maximum duration of graceful close, from the first disconnect.
    /// Acknowledgements and keepalives continue during close, so the grace
    /// may exceed `timeout_ms` while the remote is making room for data.
    pub close_grace_ms: u64,
    /// Additional sends of each unacknowledged reliable fragment after
    /// disconnect, independent of its earlier sends. A fragment first sent
    /// during close also gets this many resends, within `close_grace_ms`.
    pub close_retransmits: u8,
    /// Every peer's reliable message cap, lane weights and per-lane bounds.
    pub reliable: ReliableConfig,
    /// Reliable messages held for every peer until acknowledged, across
    /// lanes. A send past it is refused with `WouldBlock`.
    pub global_reliable_outbound_messages: usize,
    /// Reliable bytes held for every peer until acknowledged; at least
    /// `reliable.max_message_bytes`.
    pub global_reliable_outbound_bytes: usize,
    /// Completed reliable messages returned from every peer in one poll.
    /// Past it, a lane holds its next message until a later poll, as a full
    /// lane does. A message consumed but not returned, from a closing peer
    /// or one closed for its fragments, is not counted, here or in
    /// `global_reliable_inbound_bytes`.
    pub global_reliable_inbound_messages: usize,
    /// Inbound reliable bytes across peers: each lane's buffered window
    /// (`WINDOW` fragments, including one held for room) and partial
    /// message, plus completed messages in one poll; at least
    /// `reliable.max_message_bytes`, with room beside a message being
    /// reassembled for the lane's window and the other lanes' and peers'
    /// traffic. It is the one inbound bound that closes a peer rather than
    /// holding it: the peer that exceeds it is disconnected with
    /// `InboundOverflow`, so it must cover every lane of `max_peers` for a
    /// healthy peer never to be. It counts bytes received: a reassembly
    /// buffer may reserve up to twice what has arrived, never past its
    /// message's declared total.
    pub global_reliable_inbound_bytes: usize,
}

impl EndpointConfig {
    /// Timing and bound defaults with caller-supplied datagram magic.
    #[must_use]
    pub const fn new(magic: [u8; 3]) -> Self {
        Self {
            magic,
            max_peers: 24,
            timeout_ms: 10_000,
            keepalive_ms: 200,
            handshake_retry_ms: 200,
            max_datagrams_per_poll: 256,
            max_packets_per_peer_flush: 64,
            challenge_responses_per_poll: 32,
            challenge_prefix_burst: 4,
            challenge_prefix_refill_ms: 1_000,
            close_grace_ms: 1_000,
            close_retransmits: 2,
            reliable: ReliableConfig::DEFAULT,
            // Sized so the shared ceilings do not bind before every lane of
            // the default peer count is full.
            global_reliable_outbound_messages: DEFAULT_LANES * DEFAULT_LANE_OUTBOUND_MESSAGES,
            global_reliable_outbound_bytes: DEFAULT_LANES * DEFAULT_LANE_OUTBOUND_BYTES,
            global_reliable_inbound_messages: DEFAULT_LANES * DEFAULT_LANE_INBOUND_MESSAGES,
            global_reliable_inbound_bytes: DEFAULT_LANES * DEFAULT_LANE_INBOUND_BYTES,
        }
    }
}

impl Default for EndpointConfig {
    fn default() -> Self {
        Self::new(*b"TST")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointRole {
    Server,
    Client,
}

/// Clockless endpoint construction or local connection-start failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndpointError {
    InvalidConfig,
    WrongRole,
    NonceZero,
    ZeroCookieKey,
    PeerIdExhausted,
}

impl std::fmt::Display for EndpointError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::InvalidConfig => "invalid UDP endpoint bounds",
            Self::WrongRole => "endpoint cannot start another client connection",
            Self::NonceZero => "UDP client nonce must be nonzero",
            Self::ZeroCookieKey => "UDP cookie key must not be all zeroes",
            Self::PeerIdExhausted => "UDP peer identity space exhausted",
        })
    }
}

impl std::error::Error for EndpointError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EndpointEvent {
    Connected {
        peer: u64,
    },
    Message {
        peer: u64,
        delivery: Delivery,
        payload: Vec<u8>,
    },
    Denied {
        peer: u64,
        reason: DenyReason,
    },
    Disconnected {
        peer: u64,
        reason: DisconnectReason,
    },
}

/// What one payload datagram may add to this side's inbound reliable state.
struct InboundLimits<'a> {
    reliable: &'a ReliableConfig,
    global_messages: usize,
    global_bytes: usize,
}

impl InboundLimits<'_> {
    /// Admits a completed `len`-byte message on `lane` if the lane's usage
    /// and the poll's global message count leave room, counting it in both.
    /// A refused message is held, not an overflow.
    fn admit(
        &self,
        lane: Lane,
        usage: &mut InboundUsage,
        delivered: &mut (usize, usize),
        len: usize,
    ) -> bool {
        let bounds = &self.reliable.lanes[lane.index()];
        if !usage.admits(len, bounds) || delivered.0 >= self.global_messages {
            return false;
        }
        usage.add(len, bounds);
        *delivered = (delivered.0 + 1, delivered.1 + len);
        true
    }
}

struct StagedPayload {
    /// Reliable and unreliable messages, in item order.
    messages: Vec<(Delivery, Vec<u8>)>,
    latest: Option<Vec<u8>>,
    /// Completed messages and bytes across peers in this poll, with this
    /// datagram's.
    delivered: (usize, usize),
    /// This peer's per-lane completed messages its caller still holds.
    peer_delivered: [InboundUsage; RELIABLE_LANES],
}

/// Applies one datagram's items to `peer`, keeping `retained` (inbound bytes
/// retained across peers) current. Nothing it completes is delivered unless
/// every item is accepted; a message its lane cannot take now is held in
/// the lane's window, not refused.
fn receive_payload_items(
    peer: &mut Peer,
    items: packet::ItemIter<'_>,
    retained: &mut usize,
    mut delivered: (usize, usize),
    limits: &InboundLimits<'_>,
) -> Result<StagedPayload, DisconnectReason> {
    let mut staged_reliable = Vec::new();
    let mut staged_latest = None;
    let mut peer_delivered = peer.delivered;
    for item in items {
        match item {
            Item::Reliable {
                lane,
                sequence,
                fragment,
                payload,
            } => {
                let state = &mut peer.reliable[lane.index()];
                let usage = &mut peer_delivered[lane.index()];
                let before = state.retained_bytes();
                let mut messages = Vec::new();
                let received = state.receive(
                    sequence,
                    fragment,
                    payload,
                    &mut |len| limits.admit(lane, usage, &mut delivered, len),
                    &mut messages,
                );
                *retained = *retained - before + state.retained_bytes();
                received.map_err(|_| DisconnectReason::ProtocolViolation)?;
                staged_reliable.extend(
                    messages
                        .into_iter()
                        .map(|message| (Delivery::Reliable(lane), message)),
                );
                if retained.saturating_add(delivered.1) > limits.global_bytes {
                    return Err(DisconnectReason::InboundOverflow);
                }
            }
            // Unreliable messages wait in no queue here, and each poll
            // reads a bounded number of datagrams, so they need no inbound
            // allowance; network duplicates are dropped.
            Item::Unreliable {
                lane,
                sequence,
                payload,
            } => {
                if payload.len() > crate::MAX_UNRELIABLE_BYTES {
                    return Err(DisconnectReason::ProtocolViolation);
                }
                if peer.unreliable[lane.index()].accept(sequence) {
                    staged_reliable.push((Delivery::Unreliable(lane), payload.to_vec()));
                }
            }
            Item::Latest { sequence, payload } => {
                if payload.len() > crate::MAX_LATEST_STATE_BYTES {
                    return Err(DisconnectReason::ProtocolViolation);
                }
                if let Some(payload) = peer.latest.receive(sequence, payload) {
                    staged_latest = Some(payload);
                }
            }
        }
    }
    Ok(StagedPayload {
        messages: staged_reliable,
        latest: staged_latest,
        delivered,
        peer_delivered,
    })
}

/// Only the remaining redundant copies are retained, never payload bytes.
struct PendingDisconnect {
    addr: SocketAddr,
    nonces: Nonces,
    copies: usize,
    expires_ms: u64,
}

pub struct Endpoint<T: DatagramTransport> {
    transport: T,
    config: EndpointConfig,
    role: EndpointRole,
    peers: BTreeMap<u64, Peer>,
    routes: BTreeMap<(SocketAddr, u64), u64>,
    next_peer: Option<u64>,
    receive_buffer: Vec<u8>,
    scratch: Vec<u8>,
    pending_events: VecDeque<EndpointEvent>,
    pending_disconnects: VecDeque<PendingDisconnect>,
    cookie_key: Option<CookieKey>,
    challenge_limiter: ChallengeLimiter,
    confirm_replays: ConfirmReplayCache,
    remaining_challenges: usize,
    now_ms: u64,
    accepting_connections: bool,
    /// Reliable messages and bytes held for every peer until acknowledged.
    outbound: (usize, usize),
    /// Inbound reliable bytes retained across peers (out-of-order fragments
    /// and partial messages).
    inbound_retained: usize,
    /// Completed reliable messages and bytes delivered in the current poll.
    poll_delivered: (usize, usize),
    /// The held lane released first in the last poll; the next poll starts
    /// after it.
    last_released_first: Option<(u64, usize)>,
}

impl<T: DatagramTransport> Endpoint<T> {
    /// Creates a server endpoint with caller-supplied cookie-key entropy.
    pub fn server(
        transport: T,
        config: EndpointConfig,
        cookie_key: [u8; 32],
    ) -> Result<Self, EndpointError> {
        if cookie_key == [0; 32] {
            return Err(EndpointError::ZeroCookieKey);
        }
        Self::new(
            transport,
            config,
            EndpointRole::Server,
            Some(CookieKey::new(cookie_key)),
        )
    }

    pub fn client(transport: T, config: EndpointConfig) -> Result<Self, EndpointError> {
        Self::new(transport, config, EndpointRole::Client, None)
    }

    fn new(
        transport: T,
        config: EndpointConfig,
        role: EndpointRole,
        cookie_key: Option<CookieKey>,
    ) -> Result<Self, EndpointError> {
        if !(1..=MAX_CONFIG_PEERS).contains(&config.max_peers)
            || config.timeout_ms == 0
            || config.timeout_ms > MAX_CONFIG_INTERVAL_MS
            || config.keepalive_ms == 0
            || config.keepalive_ms > MAX_CONFIG_INTERVAL_MS
            || config.keepalive_ms >= config.timeout_ms
            || config.handshake_retry_ms == 0
            || config.handshake_retry_ms > MAX_CONFIG_INTERVAL_MS
            || config.handshake_retry_ms >= config.timeout_ms
            || !(1..=MAX_CONFIG_DATAGRAMS_PER_POLL).contains(&config.max_datagrams_per_poll)
            || !(2..=MAX_CONFIG_PACKETS_PER_PEER_FLUSH).contains(&config.max_packets_per_peer_flush)
            || !(1..=MAX_CONFIG_CHALLENGES_PER_POLL).contains(&config.challenge_responses_per_poll)
            || !(1..=MAX_CONFIG_PREFIX_BURST).contains(&config.challenge_prefix_burst)
            || config.challenge_prefix_refill_ms == 0
            || config.challenge_prefix_refill_ms > MAX_CONFIG_INTERVAL_MS
            || config.close_grace_ms == 0
            || config.close_grace_ms > MAX_CONFIG_INTERVAL_MS
            || !(1..=MAX_CONFIG_CLOSE_RETRANSMITS).contains(&config.close_retransmits)
            || config.reliable.validate().is_err()
            || !(1..=MAX_GLOBAL_RELIABLE_MESSAGES)
                .contains(&config.global_reliable_outbound_messages)
            || !(1..=MAX_GLOBAL_RELIABLE_MESSAGES)
                .contains(&config.global_reliable_inbound_messages)
            // A shared byte ceiling below one message would refuse it forever.
            || !(config.reliable.max_message_bytes..=MAX_GLOBAL_RELIABLE_BYTES)
                .contains(&config.global_reliable_outbound_bytes)
            || !(config.reliable.max_message_bytes..=MAX_GLOBAL_RELIABLE_BYTES)
                .contains(&config.global_reliable_inbound_bytes)
        {
            return Err(EndpointError::InvalidConfig);
        }
        let remaining_challenges = config.challenge_responses_per_poll;
        Ok(Self {
            transport,
            config,
            role,
            peers: BTreeMap::new(),
            routes: BTreeMap::new(),
            next_peer: Some(1),
            receive_buffer: vec![0; packet::DATAGRAM_BYTES + 1],
            scratch: Vec::with_capacity(packet::DATAGRAM_BYTES),
            pending_events: VecDeque::new(),
            pending_disconnects: VecDeque::new(),
            cookie_key,
            challenge_limiter: ChallengeLimiter::default(),
            confirm_replays: ConfirmReplayCache::default(),
            remaining_challenges,
            now_ms: 0,
            accepting_connections: true,
            outbound: (0, 0),
            inbound_retained: 0,
            poll_delivered: (0, 0),
            last_released_first: None,
        })
    }

    #[must_use]
    pub fn transport(&self) -> &T {
        &self.transport
    }

    #[cfg(test)]
    pub(crate) const fn transport_mut(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Returns the number of allocated peers. Handshake requests never change it.
    #[must_use]
    pub fn peer_count(&self) -> usize {
        self.peers.len()
    }

    /// Returns the socket-observed address for an allocated peer.
    #[must_use]
    pub fn peer_addr(&self, peer: u64) -> Option<SocketAddr> {
        self.peers.get(&peer).map(|state| state.addr)
    }

    /// Returns one peer's shared RTT estimate.
    #[must_use]
    pub fn rtt(&self, peer: u64) -> crate::RttEstimate {
        self.peers
            .get(&peer)
            .map_or(crate::RttEstimate::default(), Peer::rtt)
    }

    /// Starts a connection with a caller-supplied nonzero nonce.
    pub fn start_connect(
        &mut self,
        server: SocketAddr,
        now_ms: u64,
        client_nonce: u64,
    ) -> Result<u64, EndpointError> {
        if self.role != EndpointRole::Client || !self.peers.is_empty() {
            return Err(EndpointError::WrongRole);
        }
        if client_nonce == 0 {
            return Err(EndpointError::NonceZero);
        }
        self.now_ms = self.now_ms.max(now_ms);
        let now_ms = self.now_ms;
        let id = self.allocate_id()?;
        let peer = Peer::new(
            server,
            Nonces {
                client: client_nonce,
                server: 0,
            },
            Handshake::ClientRequest,
            now_ms,
            &self.config.reliable,
        );
        self.routes.insert((server, client_nonce), id);
        self.peers.insert(id, peer);
        self.send_handshake(
            id,
            Kind::ConnectRequest,
            Nonces {
                client: client_nonce,
                server: 0,
            },
            now_ms,
        );
        Ok(id)
    }

    fn allocate_id(&mut self) -> Result<u64, EndpointError> {
        let id = self.next_peer.ok_or(EndpointError::PeerIdExhausted)?;
        self.next_peer = id.checked_add(1);
        Ok(id)
    }

    /// Queues a payload for `peer`, or refuses it whole: a full lane or
    /// global ceiling returns [`SendError::WouldBlock`] and leaves every
    /// peer connected.
    pub fn send(&mut self, peer: u64, delivery: Delivery, payload: &[u8]) -> Result<(), SendError> {
        let Some(state) = self
            .peers
            .get_mut(&peer)
            .filter(|state| !state.is_closing())
        else {
            return Err(if self.role == EndpointRole::Client {
                SendError::Disconnected
            } else {
                SendError::UnknownConnection
            });
        };
        match delivery {
            Delivery::Reliable(lane) => {
                if payload.len() > self.config.reliable.max_message_bytes {
                    return Err(SendError::PayloadTooLarge);
                }
                let bounds = &self.config.reliable.lanes[lane.index()];
                let state = &mut state.reliable[lane.index()];
                if !bounds.outbound_admits(state.held(), payload.len())
                    || self.outbound.0 >= self.config.global_reliable_outbound_messages
                    || self.outbound.1 + payload.len() > self.config.global_reliable_outbound_bytes
                {
                    return Err(SendError::WouldBlock);
                }
                state.enqueue(payload);
                self.outbound = (self.outbound.0 + 1, self.outbound.1 + payload.len());
                Ok(())
            }
            Delivery::Unreliable(lane) => {
                if payload.len() > crate::MAX_UNRELIABLE_BYTES {
                    return Err(SendError::PayloadTooLarge);
                }
                let bounds = &self.config.reliable.lanes[lane.index()];
                let queue = &mut state.unreliable[lane.index()];
                let (messages, bytes) = queue.queued();
                if messages >= bounds.unreliable_messages
                    || bytes + payload.len() > bounds.unreliable_bytes
                {
                    return Err(SendError::WouldBlock);
                }
                queue.push(payload);
                Ok(())
            }
            Delivery::LatestState => {
                if payload.len() > crate::MAX_LATEST_STATE_BYTES {
                    return Err(SendError::PayloadTooLarge);
                }
                state.latest.replace(payload);
                Ok(())
            }
        }
    }

    /// What `lane` of `peer` admits now: the lane's own message and byte
    /// allowances (up to the message cap while the lane holds nothing) and
    /// the endpoint's global outbound ceilings, whichever binds first. All
    /// zeros for an unknown or closing peer.
    #[must_use]
    pub fn capacity(&self, peer: u64, lane: Lane) -> ReliableCapacity {
        let Some(state) = self.peers.get(&peer).filter(|state| !state.is_closing()) else {
            return ReliableCapacity::default();
        };
        let lane = self.config.reliable.lanes[lane.index()].outbound_capacity(
            state.reliable[lane.index()].held(),
            self.config.reliable.max_message_bytes,
        );
        ReliableCapacity::remaining(
            lane.messages.min(
                self.config
                    .global_reliable_outbound_messages
                    .saturating_sub(self.outbound.0),
            ),
            lane.bytes.min(
                self.config
                    .global_reliable_outbound_bytes
                    .saturating_sub(self.outbound.1),
            ),
        )
    }

    /// Receives and returns what arrived. A lane delivers completed reliable
    /// messages up to its inbound bounds and the global message ceiling per
    /// poll; past them it holds the next one, unacknowledged, until a later
    /// poll, so the peer's window closes instead of the peer being closed.
    pub fn poll(&mut self, now_ms: u64) -> Vec<EndpointEvent> {
        // Messages from earlier polls are the caller's now.
        self.poll_within(now_ms, |_, _| InboundUsage::default())
    }

    /// [`Self::poll`] for a caller that still holds completed messages from
    /// earlier polls, `holding(peer, lane)` on each lane: a lane delivers
    /// only what fits its inbound bounds beside them.
    pub(crate) fn poll_within(
        &mut self,
        now_ms: u64,
        holding: impl Fn(u64, Lane) -> InboundUsage,
    ) -> Vec<EndpointEvent> {
        self.now_ms = self.now_ms.max(now_ms);
        let now_ms = self.now_ms;
        self.remaining_challenges = self.config.challenge_responses_per_poll;
        self.poll_delivered = (0, 0);
        for (&id, peer) in &mut self.peers {
            peer.latest_event_index = None;
            peer.delivered = std::array::from_fn(|index| holding(id, lane_at(index)));
        }
        let mut events: Vec<_> = self.pending_events.drain(..).collect();
        self.release_held(&mut events);
        let mut buffer = std::mem::take(&mut self.receive_buffer);
        for _ in 0..self.config.max_datagrams_per_poll {
            match self.transport.receive(&mut buffer, now_ms) {
                Ok(Some((length, source))) => {
                    if length <= packet::DATAGRAM_BYTES {
                        self.handle_datagram(&buffer[..length], source, now_ms, &mut events);
                    }
                }
                Ok(None) => break,
                // A failed receive loses only its own datagram; it counts
                // toward the cap so a flood of them still ends the poll.
                Err(_) => {}
            }
        }
        self.receive_buffer = buffer;

        self.finish_closing(now_ms);
        let expired: Vec<_> = self
            .peers
            .iter()
            .filter_map(|(&id, peer)| {
                (!peer.is_closing()
                    && now_ms.saturating_sub(peer.last_receive_ms) >= self.config.timeout_ms)
                    .then_some(id)
            })
            .collect();
        for id in expired {
            self.remove_peer(id);
            events.push(EndpointEvent::Disconnected {
                peer: id,
                reason: DisconnectReason::TimedOut,
            });
        }
        events
    }

    /// Delivers the held messages each lane now has room for, in order. The
    /// held lanes take turns going first, so when the global message
    /// ceiling binds every one of them progresses. A peer whose released
    /// fragments break the framing rules is closed and delivers none. Only
    /// what is delivered counts toward the poll: a closing peer's messages
    /// and a closed peer's take no room from the lanes after them.
    fn release_held(&mut self, events: &mut Vec<EndpointEvent>) {
        let held: Vec<_> = self
            .peers
            .iter()
            .filter(|(_, peer)| peer.handshake == Handshake::Connected)
            .flat_map(|(&id, peer)| {
                (0..RELIABLE_LANES)
                    .filter(|&index| peer.reliable[index].holding())
                    .map(move |index| (id, index))
            })
            .collect();
        let split = self
            .last_released_first
            .map_or(0, |last| held.partition_point(|&stream| stream <= last));
        let order = held[split..].iter().chain(&held[..split]);
        if let Some(&first) = order.clone().next() {
            self.last_released_first = Some(first);
        }

        let limits = InboundLimits {
            reliable: &self.config.reliable,
            global_messages: self.config.global_reliable_inbound_messages,
            global_bytes: self.config.global_reliable_inbound_bytes,
        };
        // The messages to deliver, and the poll's count with them.
        let mut released: Vec<(u64, Lane, Vec<u8>)> = Vec::new();
        let mut delivered = self.poll_delivered;
        let mut violators = BTreeSet::new();
        for &(id, index) in order {
            if violators.contains(&id) {
                continue;
            }
            let peer = self.peers.get_mut(&id).expect("listed from peers");
            let lane = lane_at(index);
            let state = &mut peer.reliable[index];
            let before = state.retained_bytes();
            let before_lane = delivered;
            let mut messages = Vec::new();
            let consumed = state.consume(
                &mut |len| limits.admit(lane, &mut peer.delivered[index], &mut delivered, len),
                &mut messages,
            );
            self.inbound_retained = self.inbound_retained - before + state.retained_bytes();
            if consumed.is_err() {
                // Nothing the peer released is delivered, on this lane or
                // on those before it.
                violators.insert(id);
                delivered = before_lane;
                released.retain(|(peer, _, payload)| {
                    if *peer == id {
                        delivered = (delivered.0 - 1, delivered.1 - payload.len());
                    }
                    *peer != id
                });
            } else if peer.is_closing() {
                // Consumed so the window moves on, and discarded.
                delivered = before_lane;
            } else {
                released.extend(messages.into_iter().map(|payload| (id, lane, payload)));
            }
        }
        self.poll_delivered = delivered;
        events.extend(
            released
                .into_iter()
                .map(|(peer, lane, payload)| EndpointEvent::Message {
                    peer,
                    delivery: Delivery::Reliable(lane),
                    payload,
                }),
        );
        for id in violators {
            self.drop_peer(id, DisconnectReason::ProtocolViolation, true);
        }
    }

    pub fn flush(&mut self, now_ms: u64) {
        self.now_ms = self.now_ms.max(now_ms);
        let now_ms = self.now_ms;
        self.flush_disconnects(now_ms);
        let ids: Vec<_> = self.peers.keys().copied().collect();
        for id in ids {
            self.flush_peer(id, now_ms);
        }
        self.finish_closing(now_ms);
    }

    /// Stops admission to `peer` and closes it once what it accepted is
    /// acknowledged, or `close_grace_ms` from now. The next poll reports it
    /// `Disconnected { Local }`, and nothing about it follows, whatever the
    /// peer does afterwards. A peer this endpoint no longer has, its end
    /// already queued, is left alone.
    pub fn disconnect(&mut self, peer: u64, now_ms: u64) {
        let deadline_ms = self
            .now_ms
            .max(now_ms)
            .saturating_add(self.config.close_grace_ms);
        self.disconnect_by(peer, now_ms, deadline_ms);
    }

    /// [`Self::disconnect`] for a close its caller began earlier: whatever
    /// is still unacknowledged at `deadline_ms` is abandoned.
    pub(crate) fn disconnect_by(&mut self, peer: u64, now_ms: u64, deadline_ms: u64) {
        self.now_ms = self.now_ms.max(now_ms);
        let now_ms = self.now_ms;
        let Some(state) = self.peers.get(&peer) else {
            return;
        };
        let handshake = state.handshake;
        if !state.is_closing() {
            self.pending_events.push_back(EndpointEvent::Disconnected {
                peer,
                reason: DisconnectReason::Local,
            });
        }
        if handshake != Handshake::Connected {
            self.remove_and_notify(peer, now_ms);
            return;
        }
        if let Some(state) = self.peers.get_mut(&peer) {
            state.latest.clear();
            if !state.is_closing() {
                for lane in &mut state.reliable {
                    lane.begin_close();
                }
                state.close_grace = Some(CloseGrace { deadline_ms });
            }
        }
        self.flush_peer(peer, now_ms);
        self.finish_closing(now_ms);
    }

    pub fn stop_admission(&mut self) {
        self.accepting_connections = false;
    }

    /// The earliest time at which [`Self::poll`] or [`Self::flush`] would
    /// do something with no datagram arriving and nothing new from the
    /// caller: an event to report, a retransmission, keepalive, owed
    /// acknowledgement or handshake retry to send, a held message to offer
    /// again, a timeout or a close falling due, or work a flush left for
    /// the next. A time not after the last poll or flush means at once;
    /// `None` that nothing is pending, as on a server with no peers. An
    /// event-driven caller sleeps until then, or until its socket is
    /// readable.
    #[cfg(any(test, not(target_arch = "wasm32")))]
    pub(crate) fn next_deadline_ms(&self) -> Option<u64> {
        if !self.pending_events.is_empty() || !self.pending_disconnects.is_empty() {
            return Some(self.now_ms);
        }
        self.peers
            .values()
            .map(|peer| self.peer_deadline_ms(peer))
            .min()
    }

    /// [`Self::next_deadline_ms`] for one peer, which always has a
    /// handshake retry or a keepalive ahead.
    #[cfg(any(test, not(target_arch = "wasm32")))]
    fn peer_deadline_ms(&self, peer: &Peer) -> u64 {
        let now_ms = self.now_ms;
        let timeout = peer.last_receive_ms.saturating_add(self.config.timeout_ms);
        if peer.handshake != Handshake::Connected {
            let retry = if peer.handshake_send_blocked {
                now_ms
            } else {
                peer.last_handshake_send_ms
                    .saturating_add(self.config.handshake_retry_ms)
            };
            return retry.min(timeout);
        }
        let max_retransmits = peer.is_closing().then_some(self.config.close_retransmits);
        let rto_ms = peer.rto_ms();
        // What the next poll or flush takes as things stand: a held message
        // offered again, an acknowledgement owed, and whatever a flush would
        // send, which is what the last one left for its budget or a refused
        // send.
        let waiting = peer.ack_dirty()
            || peer.latest.is_queued()
            || (0..RELIABLE_LANES).any(|lane| {
                peer.reliable[lane].holding()
                    || peer
                        .peek(lane, now_ms, rto_ms, max_retransmits, &[])
                        .is_some()
            });
        if waiting {
            return now_ms;
        }
        let resend = peer
            .reliable
            .iter()
            .filter_map(|lane| lane.next_due_ms(rto_ms, max_retransmits))
            .min();
        let keepalive = peer.last_send_ms.saturating_add(self.config.keepalive_ms);
        let sends = resend.map_or(keepalive, |resend| resend.min(keepalive));
        if let Some(grace) = peer.close_grace {
            return sends.min(grace.deadline_ms);
        }
        let stall_bound_ms = self.stall_bound_ms();
        let stall = peer
            .reliable
            .iter()
            .filter_map(|lane| lane.stall_deadline_ms(stall_bound_ms))
            .min();
        stall.map_or(sends, |stall| stall.min(sends)).min(timeout)
    }

    /// How long a lane's unheld fragment may go without anything of the
    /// lane newly acknowledged before its peer is closed. Generous, as
    /// `ENet`'s limits are: a stall `timeout_ms` tolerates ends within
    /// `timeout_ms` of the fragment's first send, leaving more than
    /// `timeout_ms + 2 * MAX_RTO_MS` for the peer to take it once it
    /// answers again, so only a peer that never takes it is closed.
    const fn stall_bound_ms(&self) -> u64 {
        2 * (self.config.timeout_ms + MAX_RTO_MS)
    }

    fn flush_peer(&mut self, id: u64, now_ms: u64) {
        let Some(handshake) = self.peers.get(&id).map(|peer| peer.handshake) else {
            return;
        };
        if handshake != Handshake::Connected {
            self.flush_handshake_peer(id, now_ms);
            return;
        }

        let bound_ms = self.stall_bound_ms();
        if self
            .peers
            .get(&id)
            .is_some_and(|peer| !peer.is_closing() && peer.stalled(now_ms, bound_ms))
        {
            self.drop_peer(id, DisconnectReason::TimedOut, true);
            return;
        }

        let max_packets = self.config.max_packets_per_peer_flush;
        let (packet_count, blocked) = self.flush_payloads(id, now_ms, max_packets);
        if !blocked {
            self.flush_acks_and_keepalive(id, now_ms, packet_count, max_packets);
        }
        self.peers.get_mut(&id).expect("peer exists").end_flush();
    }

    fn flush_handshake_peer(&mut self, id: u64, now_ms: u64) {
        let peer = self.peers.get(&id).expect("peer exists");
        if !peer.handshake_send_blocked
            && now_ms.saturating_sub(peer.last_handshake_send_ms) < self.config.handshake_retry_ms
        {
            return;
        }
        let request = Nonces {
            client: peer.nonces.client,
            server: 0,
        };
        let (kind, nonces) = match peer.handshake {
            Handshake::ClientRequest => (Kind::ConnectRequest, request),
            Handshake::ClientConfirm if peer.confirms_sent >= CONFIRMS_PER_COOKIE => {
                (Kind::ConnectRequest, request)
            }
            Handshake::ClientConfirm => (Kind::ConnectConfirm, peer.nonces),
            Handshake::Connected => return,
        };
        self.send_handshake(id, kind, nonces, now_ms);
    }

    fn send_handshake(&mut self, id: u64, kind: Kind, nonces: Nonces, now_ms: u64) {
        let addr = self.peers[&id].addr;
        let accepted = self.send_control(addr, kind, nonces, now_ms);
        let peer = self.peers.get_mut(&id).expect("peer exists");
        peer.handshake_send_blocked = !accepted;
        if accepted {
            if kind == Kind::ConnectRequest {
                // Asking again keeps the cookie for a late accept/payload.
                peer.handshake = Handshake::ClientRequest;
            } else {
                peer.confirms_sent += 1;
            }
            peer.last_handshake_send_ms = now_ms;
            peer.last_send_ms = now_ms;
        }
    }

    /// Sends up to `budget` payload datagrams, packing items into each in
    /// order while the next fits beside every acknowledgement the peer
    /// carries: the pending latest state first, then lane items, the lane of
    /// each chosen by deficit round robin and, within a lane, a due
    /// retransmission first (netcode.md 12, 14). An item that does not fit
    /// starts the next datagram, beside the acknowledgements that fit when
    /// it is too large for all of them; one left when the budget is spent
    /// is neither taken nor charged and waits for a later flush.
    fn flush_payloads(&mut self, id: u64, now_ms: u64, budget: usize) -> (usize, bool) {
        let peer = self.peers.get_mut(&id).expect("peer exists");
        let max_retransmits = peer.is_closing().then_some(self.config.close_retransmits);
        let rto_ms = peer.rto_ms();
        let room = packet::DATAGRAM_BYTES
            - packet::BASE_HEADER_LEN
            - packet::acks_len(&peer.acks(packet::ALL_ACKS_LEN));
        let mut latest = peer.latest.take();
        let mut packet_count = 0;
        let mut items = Vec::new();
        let mut staged: [Vec<u16>; RELIABLE_LANES] = Default::default();
        while packet_count < budget {
            let before_scheduler = peer.scheduler.clone();
            let before_turn = peer.unreliable_turn;
            let mut used = latest
                .as_ref()
                .map_or(0, |(_, payload)| packet::item_len(payload.len()));
            loop {
                let mut scheduler = peer.scheduler.clone();
                let Some(index) = scheduler.next(|lane| {
                    peer.peek(lane, now_ms, rto_ms, max_retransmits, &staged[lane])
                        .is_some()
                }) else {
                    break;
                };
                let (next, len) = peer
                    .peek(index, now_ms, rto_ms, max_retransmits, &staged[index])
                    .expect("the scheduler picked a sendable lane");
                if used > 0 && used + len > room {
                    break;
                }
                peer.scheduler = scheduler;
                let item = peer.take(index, next);
                if let Outgoing::Reliable { sequence, .. } = &item {
                    staged[index].push(*sequence);
                }
                items.push((index, item));
                used += len;
            }
            if used == 0 {
                break;
            }
            let acks = peer.acks(packet::DATAGRAM_BYTES - packet::BASE_HEADER_LEN - used);
            packet::begin_payload(&mut self.scratch, self.config.magic, peer.nonces, &acks);
            if let Some((sequence, payload)) = &latest {
                packet::push_latest(&mut self.scratch, *sequence, payload);
            }
            for (index, outgoing) in &items {
                let lane = lane_at(*index);
                match outgoing {
                    Outgoing::Reliable { sequence, .. } => {
                        let (fragment, bytes) = peer.reliable[*index]
                            .fragment(*sequence)
                            .expect("a staged fragment is in flight");
                        packet::push_reliable(&mut self.scratch, lane, *sequence, fragment, bytes);
                    }
                    Outgoing::Unreliable(sequence, payload) => {
                        packet::push_unreliable(&mut self.scratch, lane, *sequence, payload);
                    }
                }
            }
            if self
                .transport
                .send(peer.addr, &self.scratch, now_ms)
                .is_err_and(|error| retryable(&error))
            {
                // Roll back only this datagram; earlier accepted datagrams
                // keep their scheduling, sequence, and transmission history.
                for (index, outgoing) in items.into_iter().rev() {
                    match outgoing {
                        Outgoing::Reliable { admitted: true, .. } => {
                            peer.reliable[index].undo_admit();
                        }
                        Outgoing::Reliable {
                            admitted: false, ..
                        } => {}
                        Outgoing::Unreliable(sequence, payload) => {
                            peer.unreliable[index].restore(sequence, payload);
                        }
                    }
                }
                if let Some((sequence, payload)) = latest {
                    peer.latest.restore(sequence, payload);
                }
                peer.scheduler = before_scheduler;
                peer.unreliable_turn = before_turn;
                return (packet_count, true);
            }
            for (index, outgoing) in &items {
                if let Outgoing::Reliable { sequence, .. } = outgoing {
                    peer.reliable[*index].mark_sent(*sequence, now_ms);
                }
            }
            items.clear();
            staged.iter_mut().for_each(Vec::clear);
            latest = None;
            peer.sent_acks(&acks);
            peer.last_send_ms = now_ms;
            packet_count += 1;
        }
        (packet_count, false)
    }

    /// Sends the acknowledgements no payload datagram had room for, or a
    /// keepalive when nothing else went out, within the budget.
    fn flush_acks_and_keepalive(
        &mut self,
        id: u64,
        now_ms: u64,
        packet_count: usize,
        max_packets: usize,
    ) {
        let peer = self.peers.get_mut(&id).expect("peer exists");
        let keepalive = peer.ack_dirty()
            || (packet_count == 0
                && now_ms.saturating_sub(peer.last_send_ms) >= self.config.keepalive_ms);
        if keepalive && packet_count < max_packets {
            let acks = peer.acks(packet::ALL_ACKS_LEN);
            packet::begin_payload(&mut self.scratch, self.config.magic, peer.nonces, &acks);
            if self
                .transport
                .send(peer.addr, &self.scratch, now_ms)
                .is_err_and(|error| retryable(&error))
            {
                return;
            }
            peer.sent_acks(&acks);
            peer.last_send_ms = now_ms;
        }
    }

    fn handle_datagram(
        &mut self,
        bytes: &[u8],
        source: SocketAddr,
        now_ms: u64,
        events: &mut Vec<EndpointEvent>,
    ) {
        let Some(parsed) = packet::parse(bytes, self.config.magic) else {
            if let Some(nonces) = packet::nonces(bytes, self.config.magic)
                && let Some(id) = self.match_peer(source, nonces)
            {
                self.drop_peer(id, DisconnectReason::ProtocolViolation, true);
            }
            return;
        };
        match parsed {
            Parsed::Control { kind, nonces } => {
                self.handle_control(kind, nonces, source, now_ms, events);
            }
            Parsed::Payload {
                nonces,
                acks,
                items,
            } => {
                self.handle_payload(nonces, &acks, items, source, now_ms, events);
            }
        }
    }

    fn handle_control(
        &mut self,
        kind: Kind,
        nonces: Nonces,
        source: SocketAddr,
        now_ms: u64,
        events: &mut Vec<EndpointEvent>,
    ) {
        match kind {
            // A stopped server still answers a connection it already has,
            // whose client may be asking again after its accept was lost.
            Kind::ConnectRequest
                if self.role == EndpointRole::Server
                    && nonces.server == 0
                    && (self.accepting_connections
                        || self.routes.contains_key(&(source, nonces.client))) =>
            {
                self.handle_connect_request(nonces.client, source, now_ms);
            }
            Kind::ConnectChallenge if self.role == EndpointRole::Client && nonces.server != 0 => {
                let Some(&id) = self.routes.get(&(source, nonces.client)) else {
                    return;
                };
                let peer = self.peers.get_mut(&id).expect("route points to peer");
                // The client confirms the first challenge it gets after
                // asking. A later one answers a retried request and may
                // carry an older cookie than one the server already
                // accepted, which the server would not switch to.
                if peer.handshake == Handshake::Connected
                    || (peer.handshake == Handshake::ClientConfirm && peer.nonces != nonces)
                {
                    return;
                }
                if peer.handshake == Handshake::ClientRequest {
                    peer.confirms_sent = 0;
                }
                peer.nonces = nonces;
                peer.handshake = Handshake::ClientConfirm;
                peer.last_receive_ms = now_ms;
                self.send_handshake(id, Kind::ConnectConfirm, nonces, now_ms);
            }
            // A stopped server still answers a connection it already has,
            // whose accept may have been lost.
            Kind::ConnectConfirm if self.role == EndpointRole::Server => {
                self.handle_connect_confirm(nonces, source, now_ms, events);
            }
            Kind::ConnectAccept if self.role == EndpointRole::Client && nonces.server != 0 => {
                let Some(&id) = self.routes.get(&(source, nonces.client)) else {
                    return;
                };
                let peer = self.peers.get_mut(&id).expect("route points to peer");
                if peer.handshake == Handshake::Connected {
                    if peer.nonces != nonces {
                        return;
                    }
                } else {
                    // The accept names the cookie the server kept. After
                    // asking again, the client may have confirmed an older
                    // challenge, which the server answers with that one.
                    peer.nonces = nonces;
                    peer.handshake = Handshake::Connected;
                    events.push(EndpointEvent::Connected { peer: id });
                }
                peer.last_receive_ms = now_ms;
            }
            Kind::ConnectDeny if self.role == EndpointRole::Client => {
                // A deny answers the confirm the client sent; once connected,
                // one is late (reordered behind the accept) or forged.
                let Some(id) = self.match_peer(source, nonces) else {
                    return;
                };
                if self.peers[&id].handshake == Handshake::Connected {
                    return;
                }
                self.remove_peer(id);
                // A retried confirm may have been admitted, its accept lost
                // or overtaken by this deny; a server holding it frees the
                // slot, and one that is not ignores the disconnect.
                self.send_disconnect(source, nonces, now_ms);
                events.push(EndpointEvent::Denied {
                    peer: id,
                    reason: DenyReason::ServerFull,
                });
            }
            Kind::Disconnect => {
                let (id, issued_epoch) = if let Some(id) = self.match_peer(source, nonces) {
                    (Some(id), None)
                } else if let Some(epoch) = self.issued_cookie_epoch(source, nonces, now_ms) {
                    (
                        self.routes.get(&(source, nonces.client)).copied(),
                        Some(epoch),
                    )
                } else {
                    return;
                };
                // One the caller closed was reported `Local` already.
                if let Some(id) = id
                    && self.remove_peer(id).is_some_and(|peer| !peer.is_closing())
                {
                    events.push(EndpointEvent::Disconnected {
                        peer: id,
                        reason: DisconnectReason::Peer,
                    });
                }
                // Remember a valid closed cookie even before its confirm
                // creates a route: the disconnect may overtake that confirm.
                // Removing a peer also remembers its admitted cookie.
                if let Some(epoch) = issued_epoch {
                    self.confirm_replays.remember(
                        source,
                        nonces.client,
                        nonces.server,
                        epoch,
                        now_ms,
                    );
                }
            }
            _ => {}
        }
    }

    fn handle_connect_request(&mut self, client_nonce: u64, source: SocketAddr, now_ms: u64) {
        if client_nonce == 0 {
            return;
        }
        if self.remaining_challenges == 0
            || !self.challenge_limiter.allow(
                source,
                now_ms,
                self.config.challenge_prefix_burst,
                self.config.challenge_prefix_refill_ms,
            )
        {
            return;
        }
        self.remaining_challenges -= 1;
        if let Some(&id) = self.routes.get(&(source, client_nonce)) {
            let nonces = self.peers[&id].nonces;
            self.send_control(source, Kind::ConnectAccept, nonces, now_ms);
            return;
        }
        let cookie = self
            .cookie_key
            .as_ref()
            .expect("server endpoints own a cookie key")
            .issue(source, client_nonce, now_ms);
        self.send_control(
            source,
            Kind::ConnectChallenge,
            Nonces {
                client: client_nonce,
                server: cookie,
            },
            now_ms,
        );
    }

    fn handle_connect_confirm(
        &mut self,
        nonces: Nonces,
        source: SocketAddr,
        now_ms: u64,
        events: &mut Vec<EndpointEvent>,
    ) {
        // A stopped server admits no new route, so it spends no keyed hash
        // on one.
        if !self.accepting_connections && !self.routes.contains_key(&(source, nonces.client)) {
            return;
        }
        // The cookie admits a new connection; the one it admitted is
        // answered by its nonces alone, however old the cookie now is.
        if let Some(id) = self.match_peer(source, nonces) {
            self.peers
                .get_mut(&id)
                .expect("matched peer exists")
                .last_receive_ms = now_ms;
            self.send_control(source, Kind::ConnectAccept, nonces, now_ms);
            return;
        }
        let Some(cookie_epoch) = self.issued_cookie_epoch(source, nonces, now_ms) else {
            return;
        };

        if let Some(&id) = self.routes.get(&(source, nonces.client)) {
            let response = {
                let peer = self.peers.get_mut(&id).expect("route points to peer");
                // A late confirm may cross the accept the client already
                // adopted. Keep the admitted session's cookie; switching
                // it would make both ends reject each other's payloads.
                peer.last_receive_ms = now_ms;
                peer.nonces
            };
            self.confirm_replays.remember(
                source,
                nonces.client,
                nonces.server,
                cookie_epoch,
                now_ms,
            );
            self.send_control(source, Kind::ConnectAccept, response, now_ms);
            return;
        }

        if self
            .confirm_replays
            .contains(source, nonces.client, nonces.server, cookie_epoch)
        {
            return;
        }
        if self.peers.len() >= self.config.max_peers {
            self.send_control(source, Kind::ConnectDeny, nonces, now_ms);
            return;
        }
        let Ok(id) = self.allocate_id() else {
            self.send_control(source, Kind::ConnectDeny, nonces, now_ms);
            return;
        };
        let mut peer = Peer::new(
            source,
            nonces,
            Handshake::Connected,
            now_ms,
            &self.config.reliable,
        );
        peer.verified_cookie_epoch = Some(cookie_epoch);
        self.routes.insert((source, nonces.client), id);
        self.peers.insert(id, peer);
        self.confirm_replays
            .remember(source, nonces.client, nonces.server, cookie_epoch, now_ms);
        self.send_control(source, Kind::ConnectAccept, nonces, now_ms);
        events.push(EndpointEvent::Connected { peer: id });
    }

    fn handle_payload(
        &mut self,
        nonces: Nonces,
        acks: &Acks,
        items: packet::ItemIter<'_>,
        source: SocketAddr,
        now_ms: u64,
        events: &mut Vec<EndpointEvent>,
    ) {
        let Some(id) = self.match_peer(source, nonces) else {
            return;
        };
        let peer = self.peers.get_mut(&id).expect("matched peer exists");
        if peer.handshake != Handshake::Connected {
            // Only a server that accepted the cookie this client holds sends
            // payloads carrying it, so one stands in for a lost accept.
            if peer.nonces.server == 0 {
                return;
            }
            peer.handshake = Handshake::Connected;
            events.push(EndpointEvent::Connected { peer: id });
        }
        peer.last_receive_ms = now_ms;
        let held = peer.held();
        peer.acknowledge(acks, now_ms);
        let still_held = peer.held();
        self.outbound = (
            self.outbound.0 - (held.0 - still_held.0),
            self.outbound.1 - (held.1 - still_held.1),
        );
        let limits = InboundLimits {
            reliable: &self.config.reliable,
            global_messages: self.config.global_reliable_inbound_messages,
            global_bytes: self.config.global_reliable_inbound_bytes,
        };
        let staged = receive_payload_items(
            peer,
            items,
            &mut self.inbound_retained,
            self.poll_delivered,
            &limits,
        );
        let staged = match staged {
            Ok(staged) => staged,
            Err(reason) => {
                self.drop_peer(id, reason, true);
                return;
            }
        };
        peer.delivered = staged.peer_delivered;
        // Closing keeps the receive window and acknowledgements moving,
        // but nothing newly received is returned to the caller, so none of
        // it counts toward the poll.
        if peer.is_closing() {
            return;
        }
        self.poll_delivered = staged.delivered;
        events.extend(staged.messages.into_iter().map(|(delivery, payload)| {
            EndpointEvent::Message {
                peer: id,
                delivery,
                payload,
            }
        }));
        if let Some(payload) = staged.latest {
            let event = EndpointEvent::Message {
                peer: id,
                delivery: Delivery::LatestState,
                payload,
            };
            if let Some(index) = peer.latest_event_index {
                events[index] = event;
            } else {
                peer.latest_event_index = Some(events.len());
                events.push(event);
            }
        }
    }

    fn match_peer(&self, source: SocketAddr, nonces: Nonces) -> Option<u64> {
        let id = *self.routes.get(&(source, nonces.client))?;
        (self.peers.get(&id)?.nonces == nonces).then_some(id)
    }

    /// The current or previous epoch of a cookie this server issued to the
    /// source and client nonce. Validation does not require an admitted route.
    fn issued_cookie_epoch(&self, source: SocketAddr, nonces: Nonces, now_ms: u64) -> Option<u64> {
        self.cookie_key
            .as_ref()?
            .validate(source, nonces.client, nonces.server, now_ms)
    }

    fn send_control(&mut self, addr: SocketAddr, kind: Kind, nonces: Nonces, now_ms: u64) -> bool {
        packet::control(&mut self.scratch, self.config.magic, kind, nonces);
        !self
            .transport
            .send(addr, &self.scratch, now_ms)
            .is_err_and(|error| retryable(&error))
    }

    fn drop_peer(&mut self, id: u64, reason: DisconnectReason, notify_remote: bool) {
        if let Some(peer) = self.peers.get(&id)
            && notify_remote
        {
            let (addr, nonces) = (peer.addr, peer.nonces);
            self.send_disconnect(addr, nonces, self.now_ms);
        }
        if self.remove_peer(id).is_some_and(|peer| !peer.is_closing()) {
            self.pending_events
                .push_back(EndpointEvent::Disconnected { peer: id, reason });
        }
    }

    fn finish_closing(&mut self, now_ms: u64) {
        let finished: Vec<_> = self
            .peers
            .iter()
            .filter_map(|(&id, peer)| {
                let grace = peer.close_grace?;
                (peer.outbound_is_idle() || now_ms >= grace.deadline_ms).then_some(id)
            })
            .collect();
        for id in finished {
            self.remove_and_notify(id, now_ms);
        }
    }

    fn remove_and_notify(&mut self, id: u64, now_ms: u64) {
        let Some(peer) = self.remove_peer(id) else {
            return;
        };
        self.send_disconnect(peer.addr, peer.nonces, now_ms);
    }

    fn send_disconnect(&mut self, addr: SocketAddr, nonces: Nonces, now_ms: u64) {
        for copy in 0..DISCONNECT_SENDS {
            if !self.send_control(addr, Kind::Disconnect, nonces, now_ms) {
                self.pending_disconnects
                    .retain(|pending| pending.addr != addr || pending.nonces != nonces);
                // Notifications are best effort and bounded under repeated
                // connection churn while a socket remains unable to send.
                if self.pending_disconnects.len() == self.config.max_peers {
                    self.pending_disconnects.pop_front();
                }
                self.pending_disconnects.push_back(PendingDisconnect {
                    addr,
                    nonces,
                    copies: DISCONNECT_SENDS - copy,
                    expires_ms: now_ms.saturating_add(self.config.timeout_ms),
                });
                break;
            }
        }
    }

    fn flush_disconnects(&mut self, now_ms: u64) {
        let count = self.pending_disconnects.len();
        for _ in 0..count {
            let mut pending = self
                .pending_disconnects
                .pop_front()
                .expect("counted pending control");
            if now_ms >= pending.expires_ms {
                continue;
            }
            while pending.copies > 0 {
                if !self.send_control(pending.addr, Kind::Disconnect, pending.nonces, now_ms) {
                    break;
                }
                pending.copies -= 1;
            }
            if pending.copies > 0 {
                self.pending_disconnects.push_back(pending);
            }
        }
    }

    fn remove_peer(&mut self, id: u64) -> Option<Peer> {
        let peer = self.peers.remove(&id)?;
        let held = peer.held();
        self.outbound = (self.outbound.0 - held.0, self.outbound.1 - held.1);
        self.inbound_retained -= peer.retained_bytes();
        self.routes.remove(&(peer.addr, peer.nonces.client));
        if self.role == EndpointRole::Server
            && let Some(cookie_epoch) = peer.verified_cookie_epoch
        {
            self.confirm_replays.remember(
                peer.addr,
                peer.nonces.client,
                peer.nonces.server,
                cookie_epoch,
                self.now_ms,
            );
        }
        Some(peer)
    }
}

// The endpoint owns the connection routes and their socket. Dropping any
// adapter (including a stopped or unwinding worker) ends them before that
// socket disappears; a close already completed removed its route earlier.
impl<T: DatagramTransport> Drop for Endpoint<T> {
    fn drop(&mut self) {
        self.flush_disconnects(self.now_ms);
        while let Some((&id, _)) = self.peers.first_key_value() {
            self.remove_and_notify(id, self.now_ms);
        }
    }
}

fn lane_at(index: usize) -> Lane {
    Lane::new(u8::try_from(index).expect("lane index fits")).expect("index below RELIABLE_LANES")
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation)]
mod tests {
    use std::net::{Ipv4Addr, SocketAddrV4};
    use wasm_bindgen_test::wasm_bindgen_test;

    // The first two disconnect datagrams are lost. The surviving copy must
    // still end the real protocol session, once, before its inactivity timer.
    #[wasm_bindgen_test(unsupported = test)]
    fn dropping_an_endpoint_notifies_the_peer_despite_two_lost_disconnects() {
        use crate::udp::simulated::{SimulatedConfig, SimulatedNetwork, SimulatedTransport};
        struct LoseDisconnects {
            inner: SimulatedTransport,
            remaining: usize,
        }
        impl DatagramTransport for LoseDisconnects {
            fn send(
                &mut self,
                destination: SocketAddr,
                payload: &[u8],
                now_ms: u64,
            ) -> std::io::Result<()> {
                if matches!(
                    packet::parse(payload, *b"TST"),
                    Some(Parsed::Control {
                        kind: Kind::Disconnect,
                        ..
                    })
                ) && self.remaining > 0
                {
                    self.remaining -= 1;
                } else {
                    self.inner.send(destination, payload, now_ms)?;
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
        let network = SimulatedNetwork::new(
            SimulatedConfig {
                one_way_latency_ms: 0,
                jitter_ms: 0,
                loss_per_10k: 0,
                duplicate_per_10k: 0,
                reorder_per_10k: 0,
                ..SimulatedConfig::default()
            },
            1,
        )
        .unwrap();
        let server_addr = address(127, 0, 0, 1, 7000);
        let client_addr = address(127, 0, 0, 1, 7001);
        let mut server = Endpoint::server(
            LoseDisconnects {
                inner: network.transport(server_addr),
                remaining: 2,
            },
            EndpointConfig::default(),
            [51; 32],
        )
        .unwrap();
        let mut client =
            Endpoint::client(network.transport(client_addr), EndpointConfig::default()).unwrap();
        let peer = client.start_connect(server_addr, 0, 61).unwrap();
        let mut connected = false;
        for now in 0..100 {
            server.poll(now);
            connected |= client
                .poll(now)
                .contains(&EndpointEvent::Connected { peer });
            server.flush(now);
            client.flush(now);
            if connected {
                break;
            }
        }
        assert!(connected, "session did not connect");
        drop(server);
        assert_eq!(
            client.poll(100),
            [EndpointEvent::Disconnected {
                peer,
                reason: DisconnectReason::Peer
            }]
        );
        assert!(client.poll(101).is_empty());
    }

    /// #523: a server deny answers one confirm. Oracle: `ClientEvent::Denied`
    /// means admission was refused, so a connection already admitted cannot
    /// be denied: an accept followed by a reordered deny leaves it
    /// connected. A deny naming a cookie the client is not confirming is
    /// ignored; the matching one denies.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_deny_after_the_accept_or_for_another_cookie_is_ignored() {
        let server_addr = address(192, 0, 2, 1, 7_000);
        let confirming = Nonces {
            client: 77,
            server: 5,
        };
        let mut client =
            Endpoint::client(RecordingTransport::default(), EndpointConfig::default()).unwrap();
        let peer = client.start_connect(server_addr, 0, 77).unwrap();
        client
            .transport
            .receive_control(server_addr, Kind::ConnectChallenge, confirming);
        assert!(client.poll(1).is_empty());
        client
            .transport
            .receive_control(server_addr, Kind::ConnectAccept, confirming);
        client
            .transport
            .receive_control(server_addr, Kind::ConnectDeny, confirming);
        assert_eq!(client.poll(2), vec![EndpointEvent::Connected { peer }]);
        assert_eq!(client.peer_count(), 1);
        assert!(
            client
                .transport
                .sent
                .iter()
                .all(|datagram| parsed_control(datagram).0 != Kind::Disconnect),
            "an ignored deny ends nothing on the server"
        );

        let mut client =
            Endpoint::client(RecordingTransport::default(), EndpointConfig::default()).unwrap();
        let peer = client.start_connect(server_addr, 0, 77).unwrap();
        client
            .transport
            .receive_control(server_addr, Kind::ConnectChallenge, confirming);
        assert!(client.poll(1).is_empty());
        client.transport.receive_control(
            server_addr,
            Kind::ConnectDeny,
            Nonces {
                client: 77,
                server: 6,
            },
        );
        assert!(client.poll(2).is_empty());
        assert_eq!(client.peer_count(), 1);
        client
            .transport
            .receive_control(server_addr, Kind::ConnectDeny, confirming);
        assert_eq!(
            client.poll(3),
            vec![EndpointEvent::Denied {
                peer,
                reason: DenyReason::ServerFull,
            }]
        );
        assert_eq!(client.peer_count(), 0);
    }

    /// #568: a full server denies a client's confirm, then a slot frees and
    /// it admits the retried confirm, but the deny reaches the client
    /// before the accept. Oracle: the client reports `Denied` and so never
    /// uses the connection; the server's connection for it ends at its next
    /// poll, not after `timeout_ms`, even when the client's first disconnect
    /// is lost (#614).
    #[wasm_bindgen_test(unsupported = test)]
    fn a_deny_that_overtakes_the_accept_frees_the_servers_slot() {
        let (server_addr, client_addr, occupant) = (
            address(192, 0, 2, 1, 7_000),
            address(192, 0, 2, 2, 40_000),
            address(192, 0, 2, 3, 40_000),
        );
        let config = EndpointConfig {
            max_peers: 1,
            ..EndpointConfig::default()
        };
        let mut server =
            Endpoint::server(RecordingTransport::default(), config.clone(), [18; 32]).unwrap();
        request(&mut server, occupant, 31);
        assert!(server.poll(0).is_empty());
        let occupied = challenge_for(&server, occupant, 31);
        confirm(&mut server, occupant, occupied);
        assert_eq!(server.poll(0), [EndpointEvent::Connected { peer: 1 }]);

        let mut client = Endpoint::client(RecordingTransport::default(), config).unwrap();
        let peer = client.start_connect(server_addr, 0, 32).unwrap();
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(1).is_empty());
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert!(client.poll(1).is_empty());
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(2).is_empty());
        // The deny is held back while the occupant leaves and the retried
        // confirm is admitted.
        let (deny, others) = std::mem::take(&mut server.transport.sent)
            .into_iter()
            .partition::<Vec<_>, _>(|datagram| datagram.destination == client_addr);
        server.transport.sent = others;
        server
            .transport
            .receive_control(occupant, Kind::Disconnect, occupied);
        assert_eq!(
            server.poll(3),
            [EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::Peer,
            }]
        );
        client.flush(1_000);
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert_eq!(server.poll(1_000), [EndpointEvent::Connected { peer: 2 }]);

        for datagram in deny {
            client.transport.received.push_back(ReceivedDatagram {
                source: server_addr,
                bytes: datagram.bytes,
                fail: false,
            });
        }
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert_eq!(
            client.poll(1_001),
            [EndpointEvent::Denied {
                peer,
                reason: DenyReason::ServerFull,
            }]
        );
        // The client's first disconnect is lost.
        ferry(
            &mut client,
            client_addr,
            &mut server,
            server_addr,
            first_disconnect(),
        );
        assert_eq!(
            server.poll(1_002),
            [EndpointEvent::Disconnected {
                peer: 2,
                reason: DisconnectReason::Peer,
            }]
        );
        assert_eq!(server.peer_count(), 0);
    }

    /// #254: handshake datagrams meant for the other role are ignored — a
    /// server never reacts to a challenge, accept, or deny, and a client
    /// never reacts to a request or confirm.
    #[wasm_bindgen_test(unsupported = test)]
    fn handshake_datagrams_for_the_other_role_are_ignored() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        let stranger = address(192, 0, 2, 91, 41_000);
        for kind in [
            Kind::ConnectChallenge,
            Kind::ConnectAccept,
            Kind::ConnectDeny,
        ] {
            server.transport.receive_control(stranger, kind, nonces);
            server.transport.receive_control(source, kind, nonces);
        }
        assert!(server.poll(5).is_empty());
        assert_eq!(server.peer_count(), 1);
        assert!(
            server.transport.sent.is_empty(),
            "{:?}",
            server.transport.sent
        );

        let server_addr = address(192, 0, 2, 1, 7_000);
        let mut client =
            Endpoint::client(RecordingTransport::default(), EndpointConfig::default()).unwrap();
        client.start_connect(server_addr, 0, 77).unwrap();
        client.transport.sent.clear();
        for kind in [Kind::ConnectRequest, Kind::ConnectConfirm] {
            client.transport.receive_control(
                server_addr,
                kind,
                Nonces {
                    client: 77,
                    server: 5,
                },
            );
        }
        assert!(client.poll(1).is_empty());
        assert!(
            client.transport.sent.is_empty(),
            "{:?}",
            client.transport.sent
        );
    }

    /// Defect (#254, #268): a poll that delivers past a lane's message cap
    /// or the global per-poll cap; or a receiver that closes the peer,
    /// drops, reorders or acknowledges the excess instead of holding it.
    /// Oracle: netcode.md 11 and 12 — a poll delivers exactly the cap; the
    /// next message waits, unacknowledged and reported held on the wire,
    /// and the next poll delivers it in order with the peer still
    /// connected.
    #[wasm_bindgen_test(unsupported = test)]
    fn inbound_message_caps_deliver_exactly_the_cap_and_hold_the_rest() {
        fn items(
            server: &mut Endpoint<RecordingTransport>,
            source: SocketAddr,
            nonces: Nonces,
            count: u16,
        ) {
            let mut bytes = Vec::new();
            packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
            for sequence in 0..count {
                packet::push_reliable(
                    &mut bytes,
                    lane(3),
                    sequence,
                    Fragment::Whole,
                    &sequence.to_le_bytes(),
                );
            }
            server.transport.received.push_back(ReceivedDatagram {
                source,
                bytes,
                fail: false,
            });
        }
        fn delivered(events: &[EndpointEvent]) -> Vec<u16> {
            events
                .iter()
                .map(|event| match event {
                    EndpointEvent::Message {
                        delivery, payload, ..
                    } if *delivery == Delivery::Reliable(lane(3)) => {
                        u16::from_le_bytes(payload[..].try_into().unwrap())
                    }
                    other => panic!("unexpected {other:?}"),
                })
                .collect()
        }
        /// The lane 3 acknowledgement the next flush sends.
        fn ack(server: &mut Endpoint<RecordingTransport>, now_ms: u64) -> packet::Ack {
            server.transport.sent.clear();
            server.flush(now_ms);
            server
                .transport
                .sent
                .iter()
                .find_map(|datagram| match packet::parse(&datagram.bytes, MAGIC) {
                    Some(Parsed::Payload { acks, .. }) => acks[3],
                    _ => None,
                })
                .expect("the lane is acknowledged")
        }

        let cap = u16::try_from(crate::DEFAULT_LANE_INBOUND_MESSAGES).unwrap();
        let global = EndpointConfig {
            global_reliable_inbound_messages: 3,
            ..EndpointConfig::default()
        };
        for (config, cap) in [(EndpointConfig::default(), cap), (global, 3)] {
            let (mut server, source, nonces) = connected_server(config);
            items(&mut server, source, nonces, cap + 1);
            assert_eq!(delivered(&server.poll(2)), (0..cap).collect::<Vec<_>>());
            assert_eq!(
                ack(&mut server, 2),
                packet::Ack {
                    next: cap,
                    bits: 0,
                    held: true,
                }
            );
            assert_eq!(delivered(&server.poll(3)), vec![cap]);
            assert_eq!(
                ack(&mut server, 3),
                packet::Ack {
                    next: cap + 1,
                    bits: 0,
                    held: false,
                }
            );
            assert_eq!(server.peer_count(), 1);
        }
    }

    /// Defect: held lanes released in a fixed order, so when the global
    /// per-poll message ceiling binds one backlogged peer takes it every
    /// poll and another, held behind it, never progresses. Oracle:
    /// netcode.md 11 (other connections are never affected; a held peer is
    /// slowed, not stopped) — two peers each holding a full window of
    /// messages under a ceiling of two per poll both receive theirs in
    /// order, and the gap between their shares stays within two polls'
    /// ceiling (the poll they arrived in, and one turn) however many polls
    /// pass.
    #[wasm_bindgen_test(unsupported = test)]
    fn held_peers_share_a_binding_global_message_ceiling() {
        const CEILING: usize = 2;
        let (mut server, first, first_nonces) = connected_server(EndpointConfig {
            global_reliable_inbound_messages: CEILING,
            ..EndpointConfig::default()
        });
        let second = address(192, 0, 2, 91, 40_001);
        request(&mut server, second, 66);
        assert!(server.poll(2).is_empty());
        let second_nonces = challenge_for(&server, second, 66);
        confirm(&mut server, second, second_nonces);
        assert_eq!(server.poll(3), vec![EndpointEvent::Connected { peer: 2 }]);
        for (source, nonces) in [(first, first_nonces), (second, second_nonces)] {
            let mut bytes = Vec::new();
            packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
            for sequence in 0..super::super::reliable::WINDOW {
                packet::push_reliable(
                    &mut bytes,
                    Lane::DEFAULT,
                    sequence,
                    Fragment::Whole,
                    &sequence.to_le_bytes(),
                );
            }
            server.transport.received.push_back(ReceivedDatagram {
                source,
                bytes,
                fail: false,
            });
        }
        let mut received: BTreeMap<u64, Vec<u16>> = BTreeMap::new();
        for now in 4..18 {
            let events = server.poll(now);
            assert_eq!(events.len(), CEILING, "the ceiling binds every poll");
            for event in events {
                let EndpointEvent::Message { peer, payload, .. } = event else {
                    panic!("unexpected {event:?}");
                };
                received
                    .entry(peer)
                    .or_default()
                    .push(u16::from_le_bytes(payload[..].try_into().unwrap()));
            }
        }
        for (peer, got) in &received {
            assert!(
                got.iter().zip(0..).all(|(&a, b)| a == b),
                "peer {peer} in order, once: {got:?}"
            );
        }
        let counts: Vec<_> = [1, 2]
            .iter()
            .map(|peer| received.get(peer).map_or(0, Vec::len))
            .collect();
        assert!(
            counts.iter().max().unwrap() - counts.iter().min().unwrap() <= 2 * CEILING,
            "unfair split: {counts:?}"
        );
        assert_eq!(server.peer_count(), 2);
    }

    /// #254, #267: the global outbound allowance admits exactly its message
    /// and byte caps and refuses the next send with `WouldBlock` without
    /// touching the peer.
    #[wasm_bindgen_test(unsupported = test)]
    fn outbound_global_caps_admit_exactly_the_cap() {
        let (mut server, _, _) = connected_server(EndpointConfig {
            global_reliable_outbound_messages: 2,
            ..EndpointConfig::default()
        });
        assert_eq!(server.send(1, Delivery::RELIABLE_ORDERED, b"a"), Ok(()));
        assert_eq!(server.send(1, Delivery::RELIABLE_ORDERED, b"b"), Ok(()));
        assert_eq!(
            server.send(1, Delivery::RELIABLE_ORDERED, b"c"),
            Err(SendError::WouldBlock)
        );
        assert_eq!(server.peer_count(), 1);

        let mut config = EndpointConfig {
            global_reliable_outbound_bytes: 6,
            ..EndpointConfig::default()
        };
        config.reliable.max_message_bytes = 6;
        let (mut server, _, _) = connected_server(config);
        assert_eq!(server.send(1, Delivery::RELIABLE_ORDERED, b"abc"), Ok(()));
        assert_eq!(server.capacity(1, Lane::DEFAULT).bytes, 3);
        assert_eq!(
            server.send(1, Delivery::RELIABLE_ORDERED, b"defg"),
            Err(SendError::WouldBlock)
        );
        assert_eq!(server.send(1, Delivery::RELIABLE_ORDERED, b"def"), Ok(()));
        assert_eq!(server.peer_count(), 1);
        assert_eq!(
            server.send(1, Delivery::RELIABLE_ORDERED, b"g"),
            Err(SendError::WouldBlock)
        );
        assert_eq!(server.peer_count(), 1);
    }

    /// #254: an idle peer gets a keepalive exactly `keepalive_ms` after the
    /// last datagram and not one millisecond earlier.
    #[wasm_bindgen_test(unsupported = test)]
    fn keepalive_fires_exactly_at_the_interval() {
        let keepalive = EndpointConfig::default().keepalive_ms;
        let (mut server, _, _) = connected_server(EndpointConfig::default());
        server.flush(1_000);
        assert_eq!(server.transport.sent.len(), 1, "overdue keepalive");
        server.transport.sent.clear();
        server.flush(1_000 + keepalive - 1);
        assert!(server.transport.sent.is_empty(), "one millisecond early");
        server.flush(1_000 + keepalive);
        assert_eq!(server.transport.sent.len(), 1, "exactly on time");
    }

    /// #254: a flush sends at most `max_packets_per_peer_flush` datagrams;
    /// the rest wait for the next flush.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_flush_honours_the_per_peer_packet_budget() {
        let (mut server, _, _) = connected_server(EndpointConfig {
            max_packets_per_peer_flush: 2,
            ..EndpointConfig::default()
        });
        let big = vec![7u8; packet::MAX_RELIABLE_ITEM_PAYLOAD];
        for _ in 0..3 {
            server.send(1, Delivery::RELIABLE_ORDERED, &big).unwrap();
        }
        server.flush(10);
        assert_eq!(server.transport.sent.len(), 2);
        server.flush(11);
        assert_eq!(server.transport.sent.len(), 3);
    }

    use super::*;
    use crate::lanes::Fragment;

    const MAGIC: [u8; 3] = *b"TST";

    fn lane(index: u8) -> Lane {
        Lane::new(index).expect("test lanes exist")
    }

    /// A payload datagram acknowledging `next` on lane 0 only.
    fn lane0_ack(next: u16) -> packet::Acks {
        let mut acks = [None; RELIABLE_LANES];
        acks[0] = Some(packet::Ack {
            next,
            bits: 0,
            held: false,
        });
        acks
    }

    #[derive(Debug)]
    struct ReceivedDatagram {
        source: SocketAddr,
        bytes: Vec<u8>,
        /// The receive fails instead, as a socket error would.
        fail: bool,
    }

    #[derive(Debug)]
    struct SentDatagram {
        destination: SocketAddr,
        bytes: Vec<u8>,
        now_ms: u64,
    }

    #[derive(Default)]
    struct RecordingTransport {
        received: VecDeque<ReceivedDatagram>,
        sent: Vec<SentDatagram>,
    }

    impl RecordingTransport {
        fn receive_control(&mut self, source: SocketAddr, kind: Kind, nonces: Nonces) -> usize {
            let mut bytes = Vec::new();
            packet::control(&mut bytes, MAGIC, kind, nonces);
            let length = bytes.len();
            self.received.push_back(ReceivedDatagram {
                source,
                bytes,
                fail: false,
            });
            length
        }

        fn receive_acks(&mut self, source: SocketAddr, nonces: Nonces, acks: &packet::Acks) {
            let mut bytes = Vec::new();
            packet::begin_payload(&mut bytes, MAGIC, nonces, acks);
            self.received.push_back(ReceivedDatagram {
                source,
                bytes,
                fail: false,
            });
        }

        fn receive_ack(&mut self, source: SocketAddr, nonces: Nonces, next: u16) {
            self.receive_acks(source, nonces, &lane0_ack(next));
        }
    }

    impl DatagramTransport for RecordingTransport {
        fn send(
            &mut self,
            destination: SocketAddr,
            payload: &[u8],
            now_ms: u64,
        ) -> std::io::Result<()> {
            self.sent.push(SentDatagram {
                destination,
                bytes: payload.to_vec(),
                now_ms,
            });
            Ok(())
        }

        fn receive(
            &mut self,
            output: &mut [u8],
            _now_ms: u64,
        ) -> std::io::Result<Option<(usize, SocketAddr)>> {
            let Some(datagram) = self.received.pop_front() else {
                return Ok(None);
            };
            if datagram.fail {
                return Err(std::io::ErrorKind::ConnectionReset.into());
            }
            output[..datagram.bytes.len()].copy_from_slice(&datagram.bytes);
            Ok(Some((datagram.bytes.len(), datagram.source)))
        }
    }

    fn address(a: u8, b: u8, c: u8, d: u8, port: u16) -> SocketAddr {
        SocketAddrV4::new(Ipv4Addr::new(a, b, c, d), port).into()
    }

    fn parsed_control(datagram: &SentDatagram) -> (Kind, Nonces) {
        let Parsed::Control { kind, nonces } =
            packet::parse(&datagram.bytes, MAGIC).expect("recorded control parses")
        else {
            panic!("expected a control datagram");
        };
        (kind, nonces)
    }

    /// Every item `endpoint` put on the wire, in order.
    fn wire_items(endpoint: &Endpoint<RecordingTransport>) -> Vec<Item<'_>> {
        endpoint
            .transport
            .sent
            .iter()
            .filter_map(|datagram| match packet::parse(&datagram.bytes, MAGIC)? {
                Parsed::Payload { items, .. } => Some(items),
                Parsed::Control { .. } => None,
            })
            .flatten()
            .collect()
    }

    fn reliable_payload(datagram: &SentDatagram) -> Option<Vec<u8>> {
        let Parsed::Payload { mut items, .. } = packet::parse(&datagram.bytes, MAGIC)? else {
            return None;
        };
        items.find_map(|item| match item {
            Item::Reliable { payload, .. } => Some(payload.to_vec()),
            Item::Unreliable { .. } | Item::Latest { .. } => None,
        })
    }

    fn challenge_for(
        endpoint: &Endpoint<RecordingTransport>,
        destination: SocketAddr,
        client_nonce: u64,
    ) -> Nonces {
        endpoint
            .transport
            .sent
            .iter()
            .rev()
            .find_map(|datagram| {
                let (kind, nonces) = parsed_control(datagram);
                (datagram.destination == destination
                    && kind == Kind::ConnectChallenge
                    && nonces.client == client_nonce)
                    .then_some(nonces)
            })
            .expect("challenge was sent")
    }

    fn request(
        endpoint: &mut Endpoint<RecordingTransport>,
        source: SocketAddr,
        client_nonce: u64,
    ) -> usize {
        endpoint.transport.receive_control(
            source,
            Kind::ConnectRequest,
            Nonces {
                client: client_nonce,
                server: 0,
            },
        )
    }

    fn confirm(
        endpoint: &mut Endpoint<RecordingTransport>,
        source: SocketAddr,
        nonces: Nonces,
    ) -> usize {
        endpoint
            .transport
            .receive_control(source, Kind::ConnectConfirm, nonces)
    }

    fn connected_server(
        config: EndpointConfig,
    ) -> (Endpoint<RecordingTransport>, SocketAddr, Nonces) {
        let source = address(192, 0, 2, 90, 40_000);
        let mut server = Endpoint::server(RecordingTransport::default(), config, [9; 32]).unwrap();
        request(&mut server, source, 55);
        assert!(server.poll(0).is_empty());
        let nonces = challenge_for(&server, source, 55);
        confirm(&mut server, source, nonces);
        assert_eq!(server.poll(1), vec![EndpointEvent::Connected { peer: 1 }]);
        server.transport.sent.clear();
        (server, source, nonces)
    }

    /// #708: incoming reliable fragments after disconnect must still be
    /// acknowledged during a long grace. Observe the wire ack advancing
    /// through reassembly and a held message, without any Message event.
    #[wasm_bindgen_test(unsupported = test)]
    fn closing_receives_and_releases_reliable_items_without_delivering_them() {
        let mut config = EndpointConfig {
            timeout_ms: 1_000,
            close_grace_ms: 10_000,
            ..EndpointConfig::default()
        };
        config.reliable.lanes[1].inbound_messages = 1;
        let (mut server, source, nonces) = connected_server(config);
        server
            .send(1, Delivery::RELIABLE_ORDERED, b"closing")
            .unwrap();
        server.flush(2);
        server.disconnect(1, 2);
        assert_eq!(
            server.poll(2),
            [EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::Local,
            }]
        );

        let mut bytes = Vec::new();
        packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
        packet::push_reliable(&mut bytes, lane(1), 0, Fragment::First { total: 6 }, b"abc");
        packet::push_reliable(&mut bytes, lane(1), 1, Fragment::Last, b"def");
        packet::push_reliable(&mut bytes, lane(1), 2, Fragment::Whole, b"held");
        packet::push_unreliable(&mut bytes, lane(1), 0, b"unreliable");
        packet::push_latest(&mut bytes, 0, b"latest");
        server.transport.received.push_back(ReceivedDatagram {
            source,
            bytes,
            fail: false,
        });

        for (now, next, held) in [(3, 2, true), (4, 3, false), (6_000, 3, false)] {
            assert!(server.poll(now).is_empty(), "closing never surfaces items");
            server.transport.sent.clear();
            server.flush(now);
            let ack = server
                .transport
                .sent
                .iter()
                .find_map(|datagram| match packet::parse(&datagram.bytes, MAGIC) {
                    Some(Parsed::Payload { acks, .. }) => acks[1],
                    _ => None,
                })
                .expect("closing peer sends an acknowledgement");
            assert_eq!((ack.next, ack.held), (next, held));
        }
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn graceful_close_delivers_reliable_reason_before_disconnect_on_ack() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        server
            .send(1, Delivery::RELIABLE_ORDERED, b"ServerClosing")
            .unwrap();
        server.flush(10);
        server.disconnect(1, 10);

        assert_eq!(
            reliable_payload(&server.transport.sent[0]),
            Some(b"ServerClosing".to_vec())
        );
        assert!(server.peers[&1].is_closing());
        assert_eq!(
            server.send(1, Delivery::RELIABLE_ORDERED, b"late"),
            Err(SendError::UnknownConnection)
        );

        server.transport.receive_ack(source, nonces, 1);
        assert_eq!(
            server.poll(50),
            vec![EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::Local,
            }]
        );
        assert!(!server.peers.contains_key(&1));
        assert_eq!(
            server
                .transport
                .sent
                .iter()
                .skip(1)
                .map(parsed_control)
                .collect::<Vec<_>>(),
            vec![(Kind::Disconnect, nonces); 3]
        );
    }

    /// #636: three losses before disconnect must not consume the graceful
    /// close's resend budget. Observe remote in-order delivery and its
    /// subsequent disconnect through both endpoint adapters.
    #[wasm_bindgen_test(unsupported = test)]
    fn graceful_close_delivers_after_three_transmissions_were_lost() {
        let (server_addr, client_addr) =
            (address(192, 0, 2, 1, 7_000), address(192, 0, 2, 2, 40_000));
        let mut server = Endpoint::server(
            RecordingTransport::default(),
            EndpointConfig::default(),
            [19; 32],
        )
        .unwrap();
        let mut client =
            Endpoint::client(RecordingTransport::default(), EndpointConfig::default()).unwrap();
        let peer = client.start_connect(server_addr, 0, 91).unwrap();
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(0).is_empty());
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert!(client.poll(0).is_empty());
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert_eq!(server.poll(0), [EndpointEvent::Connected { peer: 1 }]);
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert_eq!(client.poll(0), [EndpointEvent::Connected { peer }]);

        client
            .send(peer, Delivery::RELIABLE_ORDERED, b"before")
            .unwrap();
        for now_ms in [10, 210, 610] {
            client.flush(now_ms);
            assert_eq!(
                client
                    .transport
                    .sent
                    .iter()
                    .filter_map(reliable_payload)
                    .collect::<Vec<_>>(),
                [b"before".to_vec()],
            );
            ferry(&mut client, client_addr, &mut server, server_addr, |_| true);
            assert!(server.poll(now_ms).is_empty());
        }

        // This accepted message arrives out of order during the close and
        // must wait for the lost fragment ahead of it on the same lane.
        client
            .send(peer, Delivery::RELIABLE_ORDERED, b"after")
            .unwrap();
        client.disconnect(peer, 610);
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(610).is_empty());
        assert_eq!(
            client.poll(610),
            [EndpointEvent::Disconnected {
                peer,
                reason: DisconnectReason::Local
            }],
        );

        // The original fragment's backed-off RTO is 800 ms; its next send
        // still fits within the 1,000 ms grace from the disconnect.
        client.flush(1_410);
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert_eq!(
            server.poll(1_410),
            [
                EndpointEvent::Message {
                    peer: 1,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: b"before".to_vec()
                },
                EndpointEvent::Message {
                    peer: 1,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: b"after".to_vec()
                },
            ],
        );
        server.flush(1_410);
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert!(client.poll(1_410).is_empty());
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert_eq!(
            server.poll(1_410),
            [EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::Peer
            }],
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn graceful_close_retransmits_twice_then_expires_at_fixed_deadline() {
        let config = EndpointConfig {
            close_grace_ms: 2_000,
            close_retransmits: 2,
            ..EndpointConfig::default()
        };
        let (mut server, _source, nonces) = connected_server(config);
        server
            .send(1, Delivery::RELIABLE_ORDERED, b"Denied: deterministic")
            .unwrap();
        server.flush(10);
        server.disconnect(1, 10);
        server.transport.sent.clear();

        server.flush(5);
        server.flush(209);
        assert!(server.transport.sent.is_empty());
        server.flush(210);
        server.flush(410);
        server.flush(610);
        // Repeated disconnect must not restore the exhausted resend budget
        // or postpone the original close deadline.
        server.disconnect(1, 700);
        server.flush(1_410);
        assert_eq!(
            server
                .transport
                .sent
                .iter()
                .filter_map(reliable_payload)
                .collect::<Vec<_>>(),
            vec![
                b"Denied: deterministic".to_vec(),
                b"Denied: deterministic".to_vec()
            ]
        );
        assert!(server.peers.contains_key(&1));
        assert_eq!(
            server.poll(2_009),
            vec![EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::Local,
            }]
        );
        assert!(server.peers.contains_key(&1));

        assert!(server.poll(2_010).is_empty());
        assert!(!server.peers.contains_key(&1));
        assert_eq!(
            server
                .transport
                .sent
                .iter()
                .filter_map(|datagram| match packet::parse(&datagram.bytes, MAGIC) {
                    Some(Parsed::Control { kind, nonces }) => Some((kind, nonces)),
                    Some(Parsed::Payload { .. }) | None => None,
                })
                .collect::<Vec<_>>(),
            vec![(Kind::Disconnect, nonces); 3]
        );
    }

    /// Defect (#308): a client that confirms whichever challenge arrived
    /// last, so two challenges from either side of a cookie epoch boundary
    /// that arrive reversed leave it confirming the older cookie while the
    /// server keeps the newer, and every accept is ignored. Oracle: #308's
    /// acceptance and netcode.md 12 (the client confirms the first
    /// challenge, so the handshake completes over this reordering). The
    /// client's request and its retry straddle the 5 s epoch boundary, the
    /// newer challenge arrives first; the client connects and a message
    /// crosses.
    #[wasm_bindgen_test(unsupported = test)]
    fn challenges_reordered_across_a_cookie_epoch_still_connect() {
        let (server_addr, client_addr) =
            (address(192, 0, 2, 1, 7_000), address(192, 0, 2, 2, 40_000));
        let mut server = Endpoint::server(
            RecordingTransport::default(),
            EndpointConfig::default(),
            [14; 32],
        )
        .unwrap();
        let mut client =
            Endpoint::client(RecordingTransport::default(), EndpointConfig::default()).unwrap();
        let peer = client.start_connect(server_addr, 4_850, 71).unwrap();
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(4_900).is_empty());
        let older = std::mem::take(&mut server.transport.sent);
        client.flush(5_050);
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(5_060).is_empty());
        let newer = std::mem::take(&mut server.transport.sent);
        assert_ne!(parsed_control(&older[0]), parsed_control(&newer[0]));
        server.transport.sent = newer.into_iter().chain(older).collect();

        let mut client_events = Vec::new();
        let mut server_peer = None;
        for now in 5_070..8_000 {
            ferry(&mut server, server_addr, &mut client, client_addr, |_| {
                false
            });
            client_events.extend(client.poll(now));
            client.flush(now);
            ferry(&mut client, client_addr, &mut server, server_addr, |_| {
                false
            });
            for event in server.poll(now) {
                match event {
                    EndpointEvent::Connected { peer } if server_peer.is_none() => {
                        server_peer = Some(peer);
                    }
                    other => panic!("server: {other:?} at {now}"),
                }
            }
            server.flush(now);
            if !client_events.is_empty() {
                break;
            }
        }
        assert_eq!(client_events, [EndpointEvent::Connected { peer }]);

        let server_peer = server_peer.expect("the server connected");
        server
            .send(server_peer, Delivery::RELIABLE_ORDERED, b"welcome")
            .unwrap();
        server.flush(8_000);
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert_eq!(
            client.poll(8_001),
            [EndpointEvent::Message {
                peer,
                delivery: Delivery::RELIABLE_ORDERED,
                payload: b"welcome".to_vec(),
            }]
        );
    }

    /// Drives a client connecting to a fresh server at virtual 0 in 10 ms
    /// steps to `until_ms`, losing each datagram bound for the server or the
    /// client while `server_bound_lost` or `client_bound_lost` holds for the
    /// step that delivers it. Returns when each side reported `Connected`,
    /// and every other event either reported.
    fn handshake_through_outage(
        server_bound_lost: impl Fn(u64) -> bool,
        client_bound_lost: impl Fn(u64) -> bool,
        until_ms: u64,
    ) -> (Option<u64>, Option<u64>, Vec<EndpointEvent>) {
        let (server_addr, client_addr) =
            (address(192, 0, 2, 1, 7_000), address(192, 0, 2, 2, 40_000));
        let config = EndpointConfig {
            timeout_ms: 60_000,
            ..EndpointConfig::default()
        };
        let mut server =
            Endpoint::server(RecordingTransport::default(), config.clone(), [15; 32]).unwrap();
        let mut client = Endpoint::client(RecordingTransport::default(), config).unwrap();
        let peer = client.start_connect(server_addr, 0, 73).unwrap();
        let (mut client_connected, mut server_connected, mut others) = (None, None, Vec::new());
        for now in (0..=until_ms).step_by(10) {
            ferry(&mut client, client_addr, &mut server, server_addr, |_| {
                server_bound_lost(now)
            });
            for event in server.poll(now) {
                match event {
                    EndpointEvent::Connected { peer: 1 } if server_connected.is_none() => {
                        server_connected = Some(now);
                    }
                    other => others.push(other),
                }
            }
            server.flush(now);
            ferry(&mut server, server_addr, &mut client, client_addr, |_| {
                client_bound_lost(now)
            });
            for event in client.poll(now) {
                if event == (EndpointEvent::Connected { peer }) && client_connected.is_none() {
                    client_connected = Some(now);
                } else {
                    others.push(event);
                }
            }
            client.flush(now);
        }
        (client_connected, server_connected, others)
    }

    /// Defect (#439): a client that holds a challenge's cookie confirming
    /// it for ever, so when every confirm is lost until the cookie expires
    /// (two 5 s epochs) the server drops each later one and the handshake
    /// never completes. Oracle: #439's scenario A — the request and its
    /// challenge cross, then everything bound for the server is lost until
    /// 10 s; with the network clean from then on, both ends connect.
    #[wasm_bindgen_test(unsupported = test)]
    fn confirms_lost_until_their_cookie_expires_still_connect() {
        let (client, server, others) =
            handshake_through_outage(|now| (10..10_000).contains(&now), |_| false, 30_000);
        assert!(client.is_some_and(|at| at >= 10_000), "client: {client:?}");
        assert!(server.is_some_and(|at| at >= 10_000), "server: {server:?}");
        assert!(others.is_empty(), "{others:?}");
    }

    /// Defect (#439): a server checking a confirm's cookie before looking up
    /// the connection it already admitted, and a client ignoring that
    /// server's payloads until an accept arrives, so a client whose accept
    /// is lost until its cookie expires never connects while the server
    /// holds the connection. Oracle: #439's scenario B — the server accepts
    /// at 10 ms and everything bound for the client is lost until 10 s;
    /// with the network clean from then on, both ends connect.
    #[wasm_bindgen_test(unsupported = test)]
    fn an_accept_lost_until_its_cookie_expires_still_connects() {
        let (client, server, others) =
            handshake_through_outage(|_| false, |now| (10..10_000).contains(&now), 30_000);
        assert_eq!(server, Some(10));
        assert!(client.is_some_and(|at| at >= 10_000), "client: {client:?}");
        assert!(others.is_empty(), "{others:?}");
    }

    /// Defect (#439): a server dropping a confirm for a connection it
    /// already admitted once the cookie that admitted it is two epochs old,
    /// leaving the client unanswered. Oracle: #439's fix — the cookie gates
    /// a new connection only; a confirm carrying an admitted connection's
    /// nonces is answered with an accept carrying them at any age.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_confirm_for_an_admitted_connection_is_accepted_after_its_cookie_expires() {
        let (mut server, source, nonces) = connected_server(EndpointConfig {
            timeout_ms: 60_000,
            ..EndpointConfig::default()
        });
        confirm(&mut server, source, nonces);
        assert!(server.poll(10_000).is_empty());
        assert_eq!(
            server
                .transport
                .sent
                .iter()
                .map(|datagram| (datagram.destination, parsed_control(datagram)))
                .collect::<Vec<_>>(),
            [(source, (Kind::ConnectAccept, nonces))]
        );
    }

    /// Defect (#439): a client discarding the server's payloads while it
    /// waits for a lost accept, though they carry the nonces the server
    /// accepted it with. Oracle: #439's fix — such a payload stands in for
    /// the accept: the client reports `Connected`, then the payload's
    /// message.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_payload_completes_a_handshake_whose_accept_was_lost() {
        let (server_addr, client_addr) =
            (address(192, 0, 2, 1, 7_000), address(192, 0, 2, 2, 40_000));
        let mut server = Endpoint::server(
            RecordingTransport::default(),
            EndpointConfig::default(),
            [16; 32],
        )
        .unwrap();
        let mut client =
            Endpoint::client(RecordingTransport::default(), EndpointConfig::default()).unwrap();
        let peer = client.start_connect(server_addr, 0, 74).unwrap();
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(1).is_empty());
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert!(client.poll(2).is_empty());
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert_eq!(server.poll(3), [EndpointEvent::Connected { peer: 1 }]);
        server
            .send(1, Delivery::RELIABLE_ORDERED, b"welcome")
            .unwrap();
        server.flush(4);
        ferry(
            &mut server,
            server_addr,
            &mut client,
            client_addr,
            |datagram| {
                matches!(
                    packet::parse(&datagram.bytes, MAGIC),
                    Some(Parsed::Control {
                        kind: Kind::ConnectAccept,
                        ..
                    })
                )
            },
        );
        assert_eq!(
            client.poll(5),
            [
                EndpointEvent::Connected { peer },
                EndpointEvent::Message {
                    peer,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: b"welcome".to_vec(),
                }
            ]
        );
    }

    /// Defect (#439): a stopped server dropping a request from a connection
    /// it holds, so a client asking again after its accept was lost goes
    /// unanswered. Oracle: `stop_admission` stops new connections "without
    /// affecting existing ones" (`ServerIo`); a request carrying an admitted
    /// connection's client nonce is answered with its accept.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_stopped_server_answers_a_request_from_a_connection_it_holds() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        server.stop_admission();
        request(&mut server, source, nonces.client);
        assert!(server.poll(10).is_empty());
        assert_eq!(
            server
                .transport
                .sent
                .iter()
                .map(|datagram| (datagram.destination, parsed_control(datagram)))
                .collect::<Vec<_>>(),
            [(source, (Kind::ConnectAccept, nonces))]
        );
    }

    /// Defect (#439): a client that, after asking again, confirmed a late
    /// challenge to an earlier request discarding the server's accept for
    /// the newer cookie the server kept, so it never connects. Oracle: the
    /// server answers a confirm for an older cookie with an accept naming
    /// the one it kept; the client connects on it.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_client_holding_an_older_cookie_connects_on_the_servers_accept() {
        let (server_addr, client_addr) =
            (address(192, 0, 2, 1, 7_000), address(192, 0, 2, 2, 40_000));
        let config = EndpointConfig {
            timeout_ms: 60_000,
            ..EndpointConfig::default()
        };
        let mut server =
            Endpoint::server(RecordingTransport::default(), config.clone(), [17; 32]).unwrap();
        let mut client = Endpoint::client(RecordingTransport::default(), config).unwrap();
        let peer = client.start_connect(server_addr, 0, 76).unwrap();
        // The first challenge (cookie epoch 0) is held back.
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(0).is_empty());
        let late_challenge = std::mem::take(&mut server.transport.sent);
        // A retried request in epoch 1 is challenged and confirmed; the
        // server admits it, but its accept is lost.
        client.flush(5_000);
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(5_000).is_empty());
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert!(client.poll(5_001).is_empty());
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert_eq!(server.poll(5_002), [EndpointEvent::Connected { peer: 1 }]);
        server.transport.sent.clear();
        // Its confirms are lost until it asks again.
        let mut now = 5_001;
        while !client
            .transport
            .sent
            .iter()
            .any(|datagram| parsed_control(datagram).0 == Kind::ConnectRequest)
        {
            client.transport.sent.clear();
            now += 10;
            client.flush(now);
        }
        client.transport.sent.clear();
        // The late challenge arrives and is confirmed.
        for datagram in late_challenge {
            client.transport.received.push_back(ReceivedDatagram {
                source: server_addr,
                bytes: datagram.bytes,
                fail: false,
            });
        }
        assert!(client.poll(now).is_empty());
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(now).is_empty());
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert_eq!(client.poll(now + 1), [EndpointEvent::Connected { peer }]);
    }

    /// Defect (#307): a failed receive (Windows' `WSAEMSGSIZE` or
    /// `WSAECONNRESET`) ending the poll's reading, so a sender of oversized
    /// datagrams holds every poll to about one datagram and starves the
    /// rest. Oracle: `DatagramTransport::receive` (only `Ok(None)` means
    /// nothing is waiting): two connect requests with a failed receive
    /// between them are both challenged in one poll.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_failed_receive_skips_one_datagram_and_reading_goes_on() {
        let mut server = Endpoint::server(
            RecordingTransport::default(),
            EndpointConfig::default(),
            [13; 32],
        )
        .unwrap();
        let (first, second) = (
            address(192, 0, 2, 41, 40_000),
            address(198, 51, 100, 7, 40_000),
        );
        request(&mut server, first, 91);
        server.transport.received.push_back(ReceivedDatagram {
            source: first,
            bytes: Vec::new(),
            fail: true,
        });
        request(&mut server, second, 92);

        assert!(server.poll(0).is_empty());
        assert_eq!(
            server
                .transport
                .sent
                .iter()
                .map(|datagram| (datagram.destination, parsed_control(datagram).0))
                .collect::<Vec<_>>(),
            [
                (first, Kind::ConnectChallenge),
                (second, Kind::ConnectChallenge)
            ]
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn stopped_server_admission_allocates_no_new_peer_or_response() {
        let mut server = Endpoint::server(
            RecordingTransport::default(),
            EndpointConfig::default(),
            [10; 32],
        )
        .unwrap();
        server.stop_admission();
        request(&mut server, address(192, 0, 2, 91, 40_001), 77);

        assert!(server.poll(0).is_empty());
        assert!(server.peers.is_empty());
        assert!(server.routes.is_empty());
        assert!(server.transport.sent.is_empty());
    }

    /// Moves what `from` (at `from_addr`) sent to `to_addr` into `to`,
    /// except the datagrams `lose` picks.
    fn ferry(
        from: &mut Endpoint<RecordingTransport>,
        from_addr: SocketAddr,
        to: &mut Endpoint<RecordingTransport>,
        to_addr: SocketAddr,
        mut lose: impl FnMut(&SentDatagram) -> bool,
    ) {
        let (outgoing, others) = std::mem::take(&mut from.transport.sent)
            .into_iter()
            .partition::<Vec<_>, _>(|datagram| datagram.destination == to_addr);
        from.transport.sent = others;
        for datagram in outgoing {
            if !lose(&datagram) {
                to.transport.received.push_back(ReceivedDatagram {
                    source: from_addr,
                    bytes: datagram.bytes,
                    fail: false,
                });
            }
        }
    }

    /// A `ferry` loss rule that loses only the first disconnect.
    fn first_disconnect() -> impl FnMut(&SentDatagram) -> bool {
        let mut lost = false;
        move |datagram| {
            let disconnect = matches!(
                packet::parse(&datagram.bytes, MAGIC),
                Some(Parsed::Control {
                    kind: Kind::Disconnect,
                    ..
                })
            );
            disconnect && !std::mem::replace(&mut lost, true)
        }
    }

    /// Defect (#306): a server whose admission stopped right after it
    /// accepted a client ignoring that client's repeated confirm, so a lost
    /// accept strands a connection the server already reported; or one that
    /// now admits a new client. Oracle: `stop_admission` stops new
    /// connections "without affecting existing ones" (`ServerIo`). The
    /// first accept is lost and admission stops on `Connected`; the client
    /// still connects and messages cross both ways, while a second client
    /// challenged before the stop is not admitted by its confirm.
    #[wasm_bindgen_test(unsupported = test)]
    fn stopped_admission_still_answers_a_connected_peer_whose_accept_was_lost() {
        let server_addr = address(192, 0, 2, 1, 7_000);
        let (joining, late) = (address(192, 0, 2, 2, 40_000), address(192, 0, 2, 3, 40_000));
        let config = EndpointConfig::default();
        let mut server =
            Endpoint::server(RecordingTransport::default(), config.clone(), [12; 32]).unwrap();
        let mut client = Endpoint::client(RecordingTransport::default(), config.clone()).unwrap();
        let mut other = Endpoint::client(RecordingTransport::default(), config).unwrap();
        let peer = client.start_connect(server_addr, 0, 61).unwrap();
        other.start_connect(server_addr, 0, 62).unwrap();

        let (mut accepts_lost, mut late_after_stop) = (0, 0);
        let mut server_peer = None;
        let mut client_events = Vec::new();
        let mut other_events = Vec::new();
        for now in 1..2_000 {
            ferry(&mut client, joining, &mut server, server_addr, |_| false);
            // The late client's request arrives; its confirms only after
            // the stop.
            ferry(&mut other, late, &mut server, server_addr, |_| {
                let lost = now > 1 && server_peer.is_none();
                late_after_stop += usize::from(!lost && server_peer.is_some());
                lost
            });
            for event in server.poll(now) {
                match event {
                    EndpointEvent::Connected { peer } if server_peer.is_none() => {
                        server_peer = Some(peer);
                        server.stop_admission();
                    }
                    other => panic!("server: {other:?} at {now}"),
                }
            }
            server.flush(now);
            ferry(&mut server, server_addr, &mut client, joining, |datagram| {
                let lost = accepts_lost == 0
                    && matches!(
                        packet::parse(&datagram.bytes, MAGIC),
                        Some(Parsed::Control {
                            kind: Kind::ConnectAccept,
                            ..
                        })
                    );
                accepts_lost += usize::from(lost);
                lost
            });
            ferry(&mut server, server_addr, &mut other, late, |_| false);
            client_events.extend(client.poll(now));
            other_events.extend(other.poll(now));
            client.flush(now);
            other.flush(now);
            if client_events.contains(&EndpointEvent::Connected { peer }) {
                break;
            }
        }
        assert_eq!(accepts_lost, 1);
        assert_eq!(client_events, [EndpointEvent::Connected { peer }]);
        assert!(
            late_after_stop > 0,
            "the late client confirmed after the stop"
        );
        assert!(other_events.is_empty(), "{other_events:?}");
        assert_eq!(server.peer_count(), 1, "the late client was not admitted");

        let server_peer = server_peer.expect("the server connected first");
        server
            .send(server_peer, Delivery::RELIABLE_ORDERED, b"welcome")
            .unwrap();
        client
            .send(peer, Delivery::RELIABLE_ORDERED, b"hello")
            .unwrap();
        let (mut at_client, mut at_server) = (Vec::new(), Vec::new());
        for now in 2_000..2_100 {
            server.flush(now);
            client.flush(now);
            ferry(&mut server, server_addr, &mut client, joining, |_| false);
            ferry(&mut client, joining, &mut server, server_addr, |_| false);
            at_client.extend(client.poll(now));
            at_server.extend(server.poll(now));
        }
        assert_eq!(
            at_client,
            [EndpointEvent::Message {
                peer,
                delivery: Delivery::RELIABLE_ORDERED,
                payload: b"welcome".to_vec(),
            }]
        );
        assert_eq!(
            at_server,
            [EndpointEvent::Message {
                peer: server_peer,
                delivery: Delivery::RELIABLE_ORDERED,
                payload: b"hello".to_vec(),
            }]
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn client_disconnect_drains_queued_reliable_data_before_close() {
        let server_address = address(192, 0, 2, 92, 32_167);
        let mut client =
            Endpoint::client(RecordingTransport::default(), EndpointConfig::default()).unwrap();
        let peer = client.start_connect(server_address, 0, 94).unwrap();
        let nonces = Nonces {
            client: client.peers[&peer].nonces.client,
            server: 93,
        };
        client
            .transport
            .receive_control(server_address, Kind::ConnectChallenge, nonces);
        assert!(client.poll(1).is_empty());
        client
            .transport
            .receive_control(server_address, Kind::ConnectAccept, nonces);
        assert_eq!(client.poll(2), vec![EndpointEvent::Connected { peer }]);
        client.transport.sent.clear();
        client
            .send(peer, Delivery::RELIABLE_ORDERED, b"abandoned")
            .unwrap();

        client.disconnect(peer, 3);

        assert!(client.peers[&peer].is_closing());
        assert_eq!(
            client
                .transport
                .sent
                .iter()
                .filter_map(reliable_payload)
                .collect::<Vec<_>>(),
            vec![b"abandoned".to_vec()]
        );
        client.transport.receive_ack(server_address, nonces, 1);
        assert_eq!(
            client.poll(4),
            vec![EndpointEvent::Disconnected {
                peer,
                reason: DisconnectReason::Local,
            }]
        );
        assert!(!client.peers.contains_key(&peer));
        assert_eq!(
            client
                .transport
                .sent
                .iter()
                .filter_map(|datagram| match packet::parse(&datagram.bytes, MAGIC) {
                    Some(Parsed::Control { kind, nonces }) => Some((kind, nonces)),
                    Some(Parsed::Payload { .. }) | None => None,
                })
                .collect::<Vec<_>>(),
            vec![(Kind::Disconnect, nonces); 3]
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn spoof_flood_allocates_nothing_and_another_prefix_still_connects() {
        let config = EndpointConfig {
            max_peers: 1,
            max_datagrams_per_poll: 4_096,
            challenge_responses_per_poll: 16,
            challenge_prefix_burst: 2,
            ..EndpointConfig::default()
        };
        let mut server = Endpoint::server(RecordingTransport::default(), config, [3; 32]).unwrap();
        let mut request_length = 0;
        for index in 0..2_000_u16 {
            let host = u8::try_from(index % 250 + 1).unwrap();
            request_length = request(
                &mut server,
                address(198, 51, 100, host, 20_000 + index),
                u64::from(index) + 1,
            );
        }
        let legitimate = address(203, 0, 113, 7, 40_000);
        request(&mut server, legitimate, 9_001);

        assert!(server.poll(0).is_empty());
        assert!(server.peers.is_empty());
        assert!(server.routes.is_empty());
        assert_eq!(server.challenge_limiter.occupied(), 2);
        assert_eq!(server.transport.sent.len(), 3);
        assert!(
            server
                .transport
                .sent
                .iter()
                .all(|datagram| datagram.bytes.len() <= request_length)
        );
        let sent_after_requests = server.transport.sent.len();
        for now_ms in [200, 400, 1_000, 9_999] {
            server.flush(now_ms);
        }
        assert_eq!(server.transport.sent.len(), sent_after_requests);

        let challenge = challenge_for(&server, legitimate, 9_001);
        confirm(&mut server, legitimate, challenge);
        let events = server.poll(1);
        assert_eq!(events, vec![EndpointEvent::Connected { peer: 1 }]);
        assert_eq!(server.peers.len(), 1);
        assert_eq!(server.routes.len(), 1);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn global_challenge_budget_bounds_many_spoofed_prefixes() {
        let config = EndpointConfig {
            max_datagrams_per_poll: 2_000,
            challenge_responses_per_poll: 7,
            ..EndpointConfig::default()
        };
        let mut server = Endpoint::server(RecordingTransport::default(), config, [4; 32]).unwrap();
        for index in 0..1_000_u16 {
            request(
                &mut server,
                address(
                    10,
                    u8::try_from(index >> 8).unwrap(),
                    u8::try_from(index & 0xff).unwrap(),
                    1,
                    30_000,
                ),
                u64::from(index) + 1,
            );
        }

        assert!(server.poll(0).is_empty());
        assert_eq!(server.transport.sent.len(), 7);
        assert_eq!(server.challenge_limiter.occupied(), 7);
        assert!(server.peers.is_empty());
        assert!(server.routes.is_empty());
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn invalid_expired_cross_address_and_cross_nonce_confirms_allocate_nothing() {
        let source = address(192, 0, 2, 10, 40_000);
        let mut server = Endpoint::server(
            RecordingTransport::default(),
            EndpointConfig::default(),
            [5; 32],
        )
        .unwrap();
        request(&mut server, source, 41);
        server.poll(0);
        let challenge = challenge_for(&server, source, 41);
        server.transport.sent.clear();

        confirm(&mut server, address(192, 0, 2, 10, 40_001), challenge);
        confirm(
            &mut server,
            source,
            Nonces {
                client: challenge.client + 1,
                server: challenge.server,
            },
        );
        confirm(
            &mut server,
            source,
            Nonces {
                client: challenge.client,
                server: challenge.server ^ 1,
            },
        );
        confirm(&mut server, source, challenge);

        assert!(
            server
                .poll(super::super::cookie::COOKIE_EPOCH_MS * 2)
                .is_empty()
        );
        assert!(server.transport.sent.is_empty());
        assert!(server.peers.is_empty());
        assert!(server.routes.is_empty());
    }

    /// The #697 sequence up to the client adopting a newer challenge: the
    /// server has admitted the first cookie, every accept for it so far was
    /// lost, the client asked again and confirms the delayed newer cookie
    /// (held back in `delayed_confirm`), and `admitted_accept` is in flight.
    struct NewerChallengeAfterAdmission {
        server: Endpoint<RecordingTransport>,
        client: Endpoint<RecordingTransport>,
        client_peer: u64,
        server_peer: u64,
        delayed_confirm: Vec<SentDatagram>,
        admitted_accept: Vec<SentDatagram>,
    }

    const SERVER_ADDR: SocketAddr =
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 1), 7_000));
    const CLIENT_ADDR: SocketAddr =
        SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(192, 0, 2, 2), 40_000));

    fn newer_challenge_after_admission() -> NewerChallengeAfterAdmission {
        let (server_addr, client_addr) = (SERVER_ADDR, CLIENT_ADDR);
        let mut server = Endpoint::server(
            RecordingTransport::default(),
            EndpointConfig::default(),
            [64; 32],
        )
        .unwrap();
        let mut client =
            Endpoint::client(RecordingTransport::default(), EndpointConfig::default()).unwrap();
        let client_peer = client.start_connect(server_addr, 4_900, 77).unwrap();
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(4_900).is_empty());
        let first_challenge = std::mem::take(&mut server.transport.sent);

        // This second request crosses an epoch before either challenge is
        // confirmed. Keep the newer challenge delayed in the network.
        client.flush(5_150);
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(5_150).is_empty());
        let delayed_challenge = std::mem::take(&mut server.transport.sent);
        server.transport.sent = first_challenge;
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert!(client.poll(5_160).is_empty());
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        let server_peer = match server.poll(5_170).as_slice() {
            [EndpointEvent::Connected { peer }] => *peer,
            events => panic!("server did not admit first cookie: {events:?}"),
        };
        server.transport.sent.clear(); // The first accept is lost.

        // Lose the accepts for three more confirmations. The client asks
        // again, and the server's response still names its admitted cookie.
        for now in [5_410, 5_660, 5_910] {
            client.flush(now);
            ferry(&mut client, client_addr, &mut server, server_addr, |_| {
                false
            });
            assert!(server.poll(now).is_empty());
            server.transport.sent.clear();
        }
        client.flush(6_160);
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(6_160).is_empty());
        let admitted_accept = std::mem::take(&mut server.transport.sent);

        // The delayed newer challenge arrives while the client requests.
        // Its confirmation stays delayed until after Accept(first cookie).
        server.transport.sent = delayed_challenge;
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert!(client.poll(6_170).is_empty());
        let delayed_confirm = std::mem::take(&mut client.transport.sent);
        NewerChallengeAfterAdmission {
            server,
            client,
            client_peer,
            server_peer,
            delayed_confirm,
            admitted_accept,
        }
    }

    /// A delayed newer challenge crosses the accept for an already admitted
    /// cookie. The client adopts that accept first; its newer confirmation
    /// must not change the live session's cookie or reset either lane's ARQ.
    /// Oracle: reliable messages keep flowing in both directions, in order,
    /// before and after the confirmation, with one connection event per end.
    #[wasm_bindgen_test(unsupported = test)]
    #[allow(clippy::too_many_lines)] // Keep the reordered handshake in one chronological fixture.
    fn a_late_newer_confirm_keeps_the_admitted_session_live_in_both_directions() {
        let NewerChallengeAfterAdmission {
            mut server,
            mut client,
            client_peer,
            server_peer,
            mut delayed_confirm,
            admitted_accept,
        } = newer_challenge_after_admission();
        let (server_addr, client_addr) = (SERVER_ADDR, CLIENT_ADDR);
        server.transport.sent = admitted_accept;
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert_eq!(
            client.poll(6_180),
            [EndpointEvent::Connected { peer: client_peer }]
        );

        for (index, now) in [(0_u8, 6_181), (1, 6_200)] {
            if index == 1 {
                client.transport.sent = std::mem::take(&mut delayed_confirm);
                ferry(&mut client, client_addr, &mut server, server_addr, |_| {
                    false
                });
                assert!(server.poll(6_190).is_empty(), "no second server connection");
                ferry(&mut server, server_addr, &mut client, client_addr, |_| {
                    false
                });
                assert!(client.poll(6_191).is_empty(), "no second client connection");
            }
            client
                .send(client_peer, Delivery::RELIABLE_ORDERED, &[b'C', index])
                .unwrap();
            server
                .send(server_peer, Delivery::RELIABLE_ORDERED, &[b'S', index])
                .unwrap();
            client.flush(now);
            server.flush(now);
            ferry(&mut client, client_addr, &mut server, server_addr, |_| {
                false
            });
            ferry(&mut server, server_addr, &mut client, client_addr, |_| {
                false
            });
            assert_eq!(
                server.poll(now),
                [EndpointEvent::Message {
                    peer: server_peer,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: vec![b'C', index],
                }]
            );
            assert_eq!(
                client.poll(now),
                [EndpointEvent::Message {
                    peer: client_peer,
                    delivery: Delivery::RELIABLE_ORDERED,
                    payload: vec![b'S', index],
                }]
            );
            // Complete the acknowledgements, so the next pair exercises
            // the continuing sequence rather than retransmitting the first.
            client.flush(now + 1);
            server.flush(now + 1);
            ferry(&mut client, client_addr, &mut server, server_addr, |_| {
                false
            });
            ferry(&mut server, server_addr, &mut client, client_addr, |_| {
                false
            });
            assert!(server.poll(now + 1).is_empty());
            assert!(client.poll(now + 1).is_empty());
        }
    }

    /// The client closes after adopting the newer challenge but before the
    /// accept naming the admitted cookie arrives, so its disconnect carries
    /// the newer cookie. Oracle: the server ends its connection with `Peer`
    /// on that disconnect rather than holding it until `timeout_ms`.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_disconnect_with_a_newer_issued_cookie_ends_the_admitted_connection() {
        let NewerChallengeAfterAdmission {
            mut server,
            mut client,
            client_peer,
            server_peer,
            delayed_confirm,
            ..
        } = newer_challenge_after_admission();
        client.disconnect(client_peer, 6_175);
        assert_eq!(
            client.poll(6_175),
            [EndpointEvent::Disconnected {
                peer: client_peer,
                reason: DisconnectReason::Local,
            }]
        );
        ferry(&mut client, CLIENT_ADDR, &mut server, SERVER_ADDR, |_| {
            false
        });
        assert_eq!(
            server.poll(6_180),
            [EndpointEvent::Disconnected {
                peer: server_peer,
                reason: DisconnectReason::Peer,
            }]
        );
        assert!(server.peers.is_empty());

        // The confirm for the newer cookie arrives after the disconnect and
        // must not admit a connection nobody holds.
        client.transport.sent = delayed_confirm;
        ferry(&mut client, CLIENT_ADDR, &mut server, SERVER_ADDR, |_| {
            false
        });
        assert!(server.poll(6_190).is_empty());
        assert!(server.peers.is_empty());
    }

    /// #709: a mid-handshake disconnect can overtake the confirm. The
    /// server must never admit that closed cookie, in either valid epoch;
    /// a forged disconnect must not prevent a legitimate confirmation.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_disconnect_before_confirm_prevents_a_ghost_connection() {
        let source = address(192, 0, 2, 20, 40_000);
        for (elapsed, forged) in [
            (0, false),
            (super::super::cookie::COOKIE_EPOCH_MS, false),
            (0, true),
        ] {
            let mut server = Endpoint::server(
                RecordingTransport::default(),
                EndpointConfig::default(),
                [6; 32],
            )
            .unwrap();
            request(&mut server, source, 77);
            assert!(server.poll(0).is_empty());
            let cookie = challenge_for(&server, source, 77);
            let disconnect = if forged {
                Nonces {
                    server: cookie.server ^ 1,
                    ..cookie
                }
            } else {
                cookie
            };
            server
                .transport
                .receive_control(source, Kind::Disconnect, disconnect);
            confirm(&mut server, source, cookie);
            let events = server.poll(elapsed + 1);
            if forged {
                assert_eq!(events, [EndpointEvent::Connected { peer: 1 }]);
            } else {
                assert!(events.is_empty(), "closed cookie must never connect");
                assert_eq!(server.peer_count(), 0, "no ghost occupies a slot");
                confirm(&mut server, source, cookie);
                assert!(server.poll(elapsed + 2).is_empty());
            }
        }
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn reordered_epoch_confirm_and_replays_emit_connected_once() {
        let source = address(192, 0, 2, 20, 40_000);
        let mut server = Endpoint::server(
            RecordingTransport::default(),
            EndpointConfig::default(),
            [6; 32],
        )
        .unwrap();
        let boundary = super::super::cookie::COOKIE_EPOCH_MS;
        request(&mut server, source, 77);
        server.poll(boundary - 1);
        let old = challenge_for(&server, source, 77);
        request(&mut server, source, 77);
        server.poll(boundary);
        let current = challenge_for(&server, source, 77);
        assert_ne!(old.server, current.server);

        confirm(&mut server, source, old);
        confirm(&mut server, source, current);
        confirm(&mut server, source, old);
        let events = server.poll(boundary + 1);
        assert_eq!(events, vec![EndpointEvent::Connected { peer: 1 }]);
        assert_eq!(server.peers.len(), 1);
        assert_eq!(server.routes.len(), 1);

        request(&mut server, source, 77);
        assert!(server.poll(boundary + 2).is_empty());
        assert_eq!(server.peers.len(), 1);
        assert_eq!(server.routes.len(), 1);

        server.disconnect(1, boundary + 3);
        server.transport.sent.clear();
        confirm(&mut server, source, current);
        assert_eq!(
            server.poll(boundary + 4),
            vec![EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::Local,
            }]
        );
        assert!(server.transport.sent.is_empty());
        assert!(server.peers.is_empty());
        assert!(server.routes.is_empty());
        assert_eq!(server.confirm_replays.occupied(), 2);

        confirm(&mut server, source, old);
        assert!(server.poll(boundary + 5).is_empty());
        assert!(server.transport.sent.is_empty());
        assert!(server.peers.is_empty());
        assert!(server.routes.is_empty());
    }

    /// Defect (#440): a replay cache of 64 FIFO slots, so 64 joins from
    /// other /24s while a departed client's cookie still validates evict
    /// its confirm, and a late duplicate of that confirm reports
    /// `Connected` for a client that is gone. Oracle: #440's acceptance —
    /// the duplicate is dropped, and the client reconnects with a new
    /// challenge once its old cookie has expired.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_departed_clients_confirm_replayed_after_many_joins_is_dropped() {
        let departed = address(192, 0, 2, 40, 40_000);
        let config = EndpointConfig {
            max_peers: 128,
            ..EndpointConfig::default()
        };
        let mut server = Endpoint::server(RecordingTransport::default(), config, [8; 32]).unwrap();
        request(&mut server, departed, 1);
        server.poll(0);
        let departed_confirm = challenge_for(&server, departed, 1);
        confirm(&mut server, departed, departed_confirm);
        assert_eq!(server.poll(1), vec![EndpointEvent::Connected { peer: 1 }]);
        server.disconnect(1, 2);
        assert_eq!(
            server.poll(3),
            vec![EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::Local,
            }]
        );

        let mut now = 4;
        for join in 0..64_u8 {
            let source = address(10, join, 0, 1, 40_000);
            let nonce = u64::from(join) + 100;
            request(&mut server, source, nonce);
            server.poll(now);
            let nonces = challenge_for(&server, source, nonce);
            confirm(&mut server, source, nonces);
            assert!(matches!(
                server.poll(now + 1)[..],
                [EndpointEvent::Connected { .. }]
            ));
            now += 2;
        }
        assert!(now < super::super::cookie::COOKIE_EPOCH_MS);

        confirm(&mut server, departed, departed_confirm);
        assert!(server.poll(now).is_empty());
        assert_eq!(server.peers.len(), 64);

        let expired = super::super::cookie::COOKIE_EPOCH_MS * 2;
        request(&mut server, departed, 1);
        server.poll(expired);
        let fresh = challenge_for(&server, departed, 1);
        assert_ne!(fresh, departed_confirm);
        confirm(&mut server, departed, fresh);
        assert!(matches!(
            server.poll(expired + 1)[..],
            [EndpointEvent::Connected { .. }]
        ));
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn verified_capacity_denial_does_not_allocate_a_pending_peer() {
        let first = address(192, 0, 2, 30, 40_000);
        let second = address(198, 51, 100, 30, 40_000);
        let config = EndpointConfig {
            max_peers: 1,
            ..EndpointConfig::default()
        };
        let mut server = Endpoint::server(RecordingTransport::default(), config, [7; 32]).unwrap();

        request(&mut server, first, 1);
        server.poll(0);
        let first_cookie = challenge_for(&server, first, 1);
        confirm(&mut server, first, first_cookie);
        assert_eq!(server.poll(1), vec![EndpointEvent::Connected { peer: 1 }]);

        request(&mut server, second, 2);
        server.poll(2);
        let second_cookie = challenge_for(&server, second, 2);
        server.transport.sent.clear();
        let confirm_length = confirm(&mut server, second, second_cookie);
        assert!(server.poll(3).is_empty());

        assert_eq!(server.peers.len(), 1);
        assert_eq!(server.routes.len(), 1);
        assert_eq!(server.transport.sent.len(), 1);
        assert!(server.transport.sent[0].bytes.len() <= confirm_length);
        assert_eq!(
            parsed_control(&server.transport.sent[0]),
            (Kind::ConnectDeny, second_cookie)
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn invalid_config_and_peer_id_exhaustion_fail_without_panicking() {
        assert!(matches!(
            Endpoint::server(
                RecordingTransport::default(),
                EndpointConfig::default(),
                [0; 32]
            ),
            Err(EndpointError::ZeroCookieKey)
        ));
        let invalid = EndpointConfig {
            max_peers: MAX_CONFIG_PEERS + 1,
            ..EndpointConfig::default()
        };
        assert!(matches!(
            Endpoint::client(RecordingTransport::default(), invalid),
            Err(EndpointError::InvalidConfig)
        ));
        let invalid = EndpointConfig {
            max_datagrams_per_poll: MAX_CONFIG_DATAGRAMS_PER_POLL + 1,
            ..EndpointConfig::default()
        };
        assert!(matches!(
            Endpoint::client(RecordingTransport::default(), invalid),
            Err(EndpointError::InvalidConfig)
        ));
        for invalid in [
            EndpointConfig {
                max_packets_per_peer_flush: 1,
                ..EndpointConfig::default()
            },
            EndpointConfig {
                keepalive_ms: EndpointConfig::default().timeout_ms,
                ..EndpointConfig::default()
            },
            EndpointConfig {
                handshake_retry_ms: EndpointConfig::default().timeout_ms,
                ..EndpointConfig::default()
            },
        ] {
            assert!(matches!(
                Endpoint::client(RecordingTransport::default(), invalid),
                Err(EndpointError::InvalidConfig)
            ));
        }
        // #269: a message cap outside its range, or one that a shared byte
        // ceiling could never hold, is refused; a ceiling of exactly one
        // message is not.
        let with_cap = |cap: usize, outbound: usize, inbound: usize| {
            let mut config = EndpointConfig {
                global_reliable_outbound_bytes: outbound,
                global_reliable_inbound_bytes: inbound,
                ..EndpointConfig::default()
            };
            config.reliable.max_message_bytes = cap;
            Endpoint::client(RecordingTransport::default(), config).map(drop)
        };
        let (mib, limit) = (1 << 20, crate::RELIABLE_MESSAGE_BYTES_LIMIT);
        for (cap, outbound, inbound) in [
            (0, mib, mib),
            (limit + 1, 2 * limit, 2 * limit),
            (mib, mib - 1, mib),
            (mib, mib, mib - 1),
        ] {
            assert_eq!(
                with_cap(cap, outbound, inbound),
                Err(EndpointError::InvalidConfig),
                "{cap} {outbound} {inbound}"
            );
        }
        assert_eq!(with_cap(mib, mib, mib), Ok(()));
        assert_eq!(with_cap(limit, limit, limit), Ok(()));

        let mut client =
            Endpoint::client(RecordingTransport::default(), EndpointConfig::default()).unwrap();
        client.next_peer = Some(u64::MAX);
        assert_eq!(client.allocate_id(), Ok(u64::MAX));
        assert_eq!(client.allocate_id(), Err(EndpointError::PeerIdExhausted));
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn client_start_and_timeout_use_monotonic_caller_time_and_typed_events() {
        let server_address = address(192, 0, 2, 93, 32_167);
        let config = EndpointConfig {
            timeout_ms: 100,
            keepalive_ms: 10,
            handshake_retry_ms: 10,
            ..EndpointConfig::default()
        };
        let mut client = Endpoint::client(RecordingTransport::default(), config).unwrap();
        assert!(client.poll(500).is_empty());
        let peer = client.start_connect(server_address, 10, 95).unwrap();
        assert_eq!(client.transport.sent.last().unwrap().now_ms, 500);
        assert_eq!(client.peers[&peer].last_receive_ms, 500);
        assert_eq!(
            client.send(peer + 1, Delivery::RELIABLE_ORDERED, b"missing"),
            Err(SendError::Disconnected)
        );
        assert!(client.poll(599).is_empty());
        assert_eq!(
            client.poll(600),
            vec![EndpointEvent::Disconnected {
                peer,
                reason: DisconnectReason::TimedOut,
            }]
        );
        assert_eq!(
            client.send(peer, Delivery::RELIABLE_ORDERED, b"after-timeout"),
            Err(SendError::Disconnected)
        );
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn inbound_latest_coalesces_to_one_newest_event_per_peer_per_poll() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        for (now, first) in [(2, 0), (3, 100_u16)] {
            for sequence in first..first + 100 {
                let mut bytes = Vec::new();
                packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
                packet::push_latest(&mut bytes, sequence, &sequence.to_le_bytes());
                server.transport.received.push_back(ReceivedDatagram {
                    source,
                    bytes,
                    fail: false,
                });
            }
            assert_eq!(
                server.poll(now),
                vec![EndpointEvent::Message {
                    peer: 1,
                    delivery: Delivery::LatestState,
                    payload: (first + 99).to_le_bytes().to_vec(),
                }]
            );
        }
    }

    /// #711: release-mode benchmark for event-count-dependent coalescing.
    /// Each datagram carries 234 zero-byte unreliable items and optionally
    /// one latest item. Setup and event inspection are outside the timing.
    /// Run with `cargo test -p sgl-net --release latest_coalescing_poll_cost
    /// -- --ignored --nocapture`; compare the scaling with/without latest.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "manual release-mode performance benchmark"]
    fn latest_coalescing_poll_cost() {
        for count in [256_u16, 1_024, 4_096] {
            for with_latest in [false, true] {
                let mut samples = Vec::new();
                for _ in 0..3 {
                    let (mut server, source, nonces) = connected_server(EndpointConfig {
                        max_datagrams_per_poll: usize::from(count),
                        ..EndpointConfig::default()
                    });
                    let mut unreliable_sequence = 0_u16;
                    for sequence in 0..count {
                        let mut bytes = Vec::new();
                        packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
                        if with_latest {
                            packet::push_latest(&mut bytes, sequence, &sequence.to_le_bytes());
                        }
                        for _ in 0..234 {
                            packet::push_unreliable(&mut bytes, lane(1), unreliable_sequence, &[]);
                            unreliable_sequence = unreliable_sequence.wrapping_add(1);
                        }
                        server.transport.received.push_back(ReceivedDatagram {
                            source,
                            bytes,
                            fail: false,
                        });
                    }
                    let start = std::time::Instant::now();
                    let events = server.poll(2);
                    samples.push(start.elapsed());
                    assert_eq!(
                        events.len(),
                        usize::from(count) * 234 + usize::from(with_latest)
                    );
                    if with_latest {
                        let latest = events
                            .iter()
                            .filter_map(|event| match event {
                                EndpointEvent::Message {
                                    delivery: Delivery::LatestState,
                                    payload,
                                    ..
                                } => Some(payload),
                                _ => None,
                            })
                            .collect::<Vec<_>>();
                        assert_eq!(latest, [&(count - 1).to_le_bytes().to_vec()]);
                    }
                }
                samples.sort_unstable();
                println!(
                    "datagrams={count} latest={with_latest} events={} median_ms={:.3}",
                    usize::from(count) * 234 + usize::from(with_latest),
                    samples[1].as_secs_f64() * 1_000.0
                );
            }
        }
    }

    /// Defect (#269): a receiver that holds a large message back, or closes
    /// the peer, when it is followed or preceded in the same poll by
    /// smaller ones on its lane (a lane holding a message refusing
    /// everything else); or a lane that delivers past its bounds, or closes
    /// the peer instead of holding the excess. Oracle: the inbound rule of
    /// netcode.md 11 — beside messages within `inbound_bytes` a lane holds
    /// at most one larger message: on a lane bounded at 4 KiB, a 10 KiB
    /// message and 4 KiB of smaller ones arrive in one poll in either
    /// order; one byte more, or a second 10 KiB message, waits for the next
    /// poll, and the peer stays.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_lane_takes_one_message_past_its_inbound_bytes_beside_smaller_ones() {
        let mut config = EndpointConfig::default();
        config.reliable.lanes[1].inbound_bytes = 4 * 1024;
        let large: Vec<u8> = (0..10 * 1024_u32).map(|i| (i % 251) as u8).collect();
        let small = |len: usize| vec![7; len];
        // Each case's messages, and how many of them the first poll takes.
        let cases = [
            (vec![large.clone(), small(2_048), small(2_048)], 3),
            (vec![small(2_048), small(2_048), large.clone()], 3),
            (vec![large.clone(), small(2_048), small(2_049)], 2),
            (vec![large.clone(), large.clone()], 1),
        ];
        let payloads = |events: Vec<EndpointEvent>| -> Vec<Vec<u8>> {
            events
                .into_iter()
                .map(|event| match event {
                    EndpointEvent::Message { payload, .. } => payload,
                    other => panic!("unexpected {other:?}"),
                })
                .collect()
        };
        for (messages, first_poll) in cases {
            let (mut server, source, nonces) = connected_server(config.clone());
            let mut sequence = 0;
            for message in &messages {
                let mut start = 0;
                loop {
                    let (fragment, end) = Fragment::at(
                        message.len(),
                        start,
                        packet::MAX_RELIABLE_ITEM_PAYLOAD,
                        packet::TOTAL_LEN,
                    );
                    let mut bytes = Vec::new();
                    packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
                    packet::push_reliable(
                        &mut bytes,
                        lane(1),
                        sequence,
                        fragment,
                        &message[start..end],
                    );
                    server.transport.received.push_back(ReceivedDatagram {
                        source,
                        bytes,
                        fail: false,
                    });
                    sequence += 1;
                    start = end;
                    if end == message.len() {
                        break;
                    }
                }
            }
            assert_eq!(payloads(server.poll(2)), messages[..first_poll]);
            assert_eq!(payloads(server.poll(3)), messages[first_poll..]);
            assert_eq!(server.peer_count(), 1);
        }
    }

    /// Pushes datagrams carrying the first `count` of `message`'s fragments
    /// on lane 1 from `source`, one per datagram; all of them with `None`.
    fn push_fragments(
        server: &mut Endpoint<RecordingTransport>,
        source: SocketAddr,
        nonces: Nonces,
        message: &[u8],
        count: Option<u16>,
    ) {
        let (mut start, mut sequence) = (0, 0);
        while count.is_none_or(|count| sequence < count) {
            let (fragment, end) = Fragment::at(
                message.len(),
                start,
                packet::MAX_RELIABLE_ITEM_PAYLOAD,
                packet::TOTAL_LEN,
            );
            let mut bytes = Vec::new();
            packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
            packet::push_reliable(
                &mut bytes,
                lane(1),
                sequence,
                fragment,
                &message[start..end],
            );
            server.transport.received.push_back(ReceivedDatagram {
                source,
                bytes,
                fail: false,
            });
            if end == message.len() {
                break;
            }
            (start, sequence) = (end, sequence + 1);
        }
    }

    /// Defect (#269): a peer's partial message outliving the peer — still
    /// counted against the endpoint's inbound ceiling, or kept anywhere
    /// else — after the peer times out mid-message or disconnects, so later
    /// peers find the ceiling spent. Oracle: netcode.md 15 (partial messages
    /// go with their connection, whatever ends it): once a peer that sent
    /// half of a message is gone, a new peer completes a message that needs
    /// the whole ceiling.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_peer_that_stops_mid_message_takes_its_partial_message_with_it() {
        const CAP: usize = 16 * 1024;
        let mut config = EndpointConfig {
            global_reliable_inbound_bytes: CAP,
            timeout_ms: 1_000,
            ..EndpointConfig::default()
        };
        config.reliable.max_message_bytes = CAP;
        let message: Vec<u8> = (0..CAP).map(|i| (i % 253) as u8).collect();
        for timed_out in [true, false] {
            let (mut server, source, nonces) = connected_server(config.clone());
            push_fragments(&mut server, source, nonces, &message, Some(7));
            assert!(server.poll(2).is_empty());
            let ended = if timed_out {
                server.poll(2 + config.timeout_ms)
            } else {
                server
                    .transport
                    .receive_control(source, Kind::Disconnect, nonces);
                server.poll(3)
            };
            let reason = if timed_out {
                DisconnectReason::TimedOut
            } else {
                DisconnectReason::Peer
            };
            assert_eq!(ended, vec![EndpointEvent::Disconnected { peer: 1, reason }]);
            assert_eq!(server.peer_count(), 0);

            let now = 3 + config.timeout_ms;
            let second = address(192, 0, 2, 91, 40_001);
            request(&mut server, second, 66);
            assert!(server.poll(now).is_empty());
            let second_nonces = challenge_for(&server, second, 66);
            confirm(&mut server, second, second_nonces);
            assert_eq!(server.poll(now), vec![EndpointEvent::Connected { peer: 2 }]);
            push_fragments(&mut server, second, second_nonces, &message, None);
            assert_eq!(
                server.poll(now + 1),
                vec![EndpointEvent::Message {
                    peer: 2,
                    delivery: Delivery::Reliable(lane(1)),
                    payload: message.clone(),
                }],
                "timed out: {timed_out}"
            );
            assert!(server.poll(now + 2).is_empty());
            assert_eq!(server.peer_count(), 1);
        }
    }

    /// Defect: zero-length messages escaping a lane's message cap. Oracle:
    /// netcode.md 11 — every completed message counts, so a poll delivers
    /// the cap and the next poll the rest.
    #[wasm_bindgen_test(unsupported = test)]
    fn complete_zero_length_messages_count_toward_per_peer_inbound_cap() {
        let cap = crate::DEFAULT_LANE_INBOUND_MESSAGES;
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        let mut bytes = Vec::new();
        packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
        for sequence in 0..=u16::try_from(cap).unwrap() {
            packet::push_reliable(&mut bytes, Lane::DEFAULT, sequence, Fragment::Whole, b"");
        }
        assert!(bytes.len() <= packet::DATAGRAM_BYTES);
        server.transport.received.push_back(ReceivedDatagram {
            source,
            bytes,
            fail: false,
        });

        assert_eq!(server.poll(2).len(), cap);
        assert_eq!(
            server.poll(3),
            vec![EndpointEvent::Message {
                peer: 1,
                delivery: Delivery::RELIABLE_ORDERED,
                payload: Vec::new(),
            }]
        );
        assert_eq!(server.peer_count(), 1);
    }

    /// #268: fragments that break the reassembly table — here a
    /// continuation with no first fragment, buffered behind a whole message
    /// on another lane in the same datagram — close the peer as a protocol
    /// violation and deliver nothing from that datagram.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_continuation_without_a_first_fragment_is_a_protocol_violation() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        let mut bytes = Vec::new();
        packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
        packet::push_reliable(&mut bytes, lane(0), 0, Fragment::Whole, b"must-not-deliver");
        packet::push_reliable(&mut bytes, lane(2), 0, Fragment::Middle, b"orphan");
        server.transport.received.push_back(ReceivedDatagram {
            source,
            bytes,
            fail: false,
        });

        assert!(server.poll(2).is_empty());
        assert_eq!(server.peer_count(), 0);
        assert_eq!(
            server.poll(3),
            vec![EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::ProtocolViolation,
            }]
        );
    }

    /// Defect (#303): an unacknowledged fragment resent at a flat interval,
    /// or its resends ending the connection before `timeout_ms`. Oracle:
    /// RFC 6298 §5.5 (the timer doubles on each expiry) with the
    /// `MAX_RTO_MS` ceiling, and `timeout_ms` bounding a silent peer: from
    /// the unmeasured 200 ms timeout the resends fall 200, 400 and 800 ms
    /// apart, then every second, and the peer stays until its silence
    /// reaches `timeout_ms`.
    #[wasm_bindgen_test(unsupported = test)]
    fn unacknowledged_fragments_back_off_to_the_timeout_ceiling() {
        let (mut server, _source, _nonces) = connected_server(EndpointConfig::default());
        server
            .send(1, Delivery::RELIABLE_ORDERED, b"never-acked")
            .unwrap();
        for now in 10..=9_000 {
            server.flush(now);
        }
        assert_eq!(
            server
                .transport
                .sent
                .iter()
                .filter(|datagram| reliable_payload(datagram).is_some())
                .map(|datagram| datagram.now_ms)
                .collect::<Vec<_>>(),
            [
                10, 210, 610, 1_410, 2_410, 3_410, 4_410, 5_410, 6_410, 7_410, 8_410
            ]
        );
        assert!(server.poll(9_000).is_empty());
        assert_eq!(server.peer_count(), 1);
    }

    /// Defect (#303 review): backoff reset per lane, so a lane the peer has
    /// not acknowledged keeps its doubled timeout while another lane of the
    /// same peer is acknowledged. Oracle: RFC 9002 Appendix A.7
    /// (`OnAckReceived` zeroes the backoff on any newly acknowledged
    /// packet): lanes 0 and 1 are sent at 10 ms and resent at 210 ms, then
    /// only lane 1 is acknowledged; lane 0 is next resent one unmeasured
    /// 200 ms timeout after its last send, at 410 ms, not the doubled
    /// 610 ms.
    #[wasm_bindgen_test(unsupported = test)]
    fn an_acknowledgement_on_one_lane_resets_every_lanes_backoff() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        server
            .send(1, Delivery::Reliable(lane(0)), b"lane 0")
            .unwrap();
        server
            .send(1, Delivery::Reliable(lane(1)), b"lane 1")
            .unwrap();
        for now in 10..=700 {
            if now == 300 {
                let mut acks = [None; RELIABLE_LANES];
                acks[1] = Some(packet::Ack {
                    next: 1,
                    bits: 0,
                    held: false,
                });
                server.transport.receive_acks(source, nonces, &acks);
                assert!(server.poll(now).is_empty());
            }
            server.flush(now);
        }
        let lane0_sends: Vec<_> = server
            .transport
            .sent
            .iter()
            .filter(|datagram| match packet::parse(&datagram.bytes, MAGIC) {
                Some(Parsed::Payload { mut items, .. }) => items.any(
                    |item| matches!(item, Item::Reliable { lane: sent, .. } if sent == lane(0)),
                ),
                _ => false,
            })
            .map(|datagram| datagram.now_ms)
            .collect();
        assert_eq!(lane0_sends, [10, 210, 410]);
    }

    /// Defect (#303 review): a peer that keeps answering but never
    /// acknowledges a fragment wedging its lane forever, or being closed
    /// before a stall `timeout_ms` tolerates could have ended. Oracle: the
    /// liveness bound of netcode.md 12, 2 × (`timeout_ms` + 1 s) without
    /// progress on a lane holding an unheld fragment: 22 s at the default
    /// 10 s timeout. The client sends a keepalive every 500 ms and never
    /// acknowledges the fragment first sent at 10 ms: the server keeps the
    /// peer through 22,009 ms and closes it `TimedOut` at 22,010 ms.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_heard_peer_that_never_acknowledges_times_out_at_the_stall_bound() {
        let bound = 22_000;
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        server
            .send(1, Delivery::RELIABLE_ORDERED, b"never-acked")
            .unwrap();
        for now in 10..10 + bound {
            if now % 500 == 0 {
                server
                    .transport
                    .receive_acks(source, nonces, &[None; RELIABLE_LANES]);
            }
            assert!(server.poll(now).is_empty(), "at {now}");
            server.flush(now);
        }
        assert_eq!(server.peer_count(), 1);
        server.flush(10 + bound);
        assert_eq!(
            server.poll(10 + bound),
            vec![EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::TimedOut,
            }]
        );
    }

    /// Defect: a caller that sleeps until [`Endpoint::next_deadline_ms`]
    /// missing a resend, a keepalive or the stall bound, or never sleeping.
    /// Oracle: the resend times of RFC 6298 backoff from the unmeasured
    /// 200 ms timeout (10, 210, 610 and 1,410 ms, then every second) and
    /// netcode.md 12's stall bound, 22 s after the first send at the default
    /// timeout, as the two tests above have them; and the same script
    /// polled and flushed every millisecond. An endpoint polled and flushed
    /// only when its peer's keepalive arrives (every 500 ms) or its own
    /// deadline is due sends the same datagrams at the same times, closes
    /// the peer at 22,010 ms and reports it at once, in at most one step
    /// per keepalive either way and per resend.
    #[wasm_bindgen_test(unsupported = test)]
    fn an_endpoint_woken_only_at_its_deadlines_keeps_its_timers() {
        const CLOSED_AT_MS: u64 = 22_010;
        const PEER_KEEPALIVE_MS: u64 = 500;
        // The sent datagrams, when the close was reported, and the steps.
        let run = |every_millisecond: bool| {
            // A keepalive interval that puts none at the stall bound.
            let config = EndpointConfig {
                keepalive_ms: 270,
                ..EndpointConfig::default()
            };
            let own_keepalive_ms = config.keepalive_ms;
            let (mut server, source, nonces) = connected_server(config);
            server
                .send(1, Delivery::RELIABLE_ORDERED, b"never-acked")
                .unwrap();
            let (mut now, mut steps) = (10, 0_u64);
            loop {
                assert!(now < 2 * CLOSED_AT_MS, "never closed");
                if now % PEER_KEEPALIVE_MS == 0 {
                    server
                        .transport
                        .receive_acks(source, nonces, &[None; RELIABLE_LANES]);
                }
                let events = server.poll(now);
                if !events.is_empty() {
                    assert_eq!(
                        events,
                        [EndpointEvent::Disconnected {
                            peer: 1,
                            reason: DisconnectReason::TimedOut,
                        }]
                    );
                    assert_eq!(server.next_deadline_ms(), None, "nothing is left");
                    let sent: Vec<_> = server
                        .transport
                        .sent
                        .iter()
                        .map(|datagram| (datagram.now_ms, datagram.bytes.clone()))
                        .collect();
                    return (sent, now, steps, own_keepalive_ms);
                }
                server.flush(now);
                steps += 1;
                let arrival = (now / PEER_KEEPALIVE_MS + 1) * PEER_KEEPALIVE_MS;
                let due = server
                    .next_deadline_ms()
                    .expect("a peer has a keepalive ahead");
                now = if every_millisecond {
                    now + 1
                } else {
                    due.min(arrival).max(now + 1)
                };
            }
        };
        let (reference, reference_closed, ..) = run(true);
        let (sent, closed, steps, own_keepalive_ms) = run(false);
        assert_eq!(sent, reference);
        // The flush at the bound closes the peer; the next poll reports it.
        assert_eq!(
            (closed, reference_closed),
            (CLOSED_AT_MS + 1, CLOSED_AT_MS + 1)
        );
        let resends: Vec<_> = sent
            .iter()
            .filter(|(_, bytes)| match packet::parse(bytes, MAGIC) {
                Some(Parsed::Payload { mut items, .. }) => items.next().is_some(),
                _ => false,
            })
            .map(|(now_ms, _)| *now_ms)
            .collect();
        let expected: Vec<u64> = [10, 210, 610]
            .into_iter()
            .chain((1_410..CLOSED_AT_MS).step_by(1_000))
            .collect();
        assert_eq!(resends, expected);
        let disconnects: Vec<_> = sent
            .iter()
            .filter(|(_, bytes)| {
                matches!(
                    packet::parse(bytes, MAGIC),
                    Some(Parsed::Control {
                        kind: Kind::Disconnect,
                        ..
                    })
                )
            })
            .map(|(now_ms, _)| *now_ms)
            .collect();
        assert_eq!(disconnects, [CLOSED_AT_MS; DISCONNECT_SENDS]);
        let bound = CLOSED_AT_MS / PEER_KEEPALIVE_MS
            + CLOSED_AT_MS / own_keepalive_ms
            + expected.len() as u64
            + 2;
        assert!(steps <= bound, "{steps} steps, at most {bound}");
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn oversized_datagram_is_dropped_before_parse() {
        let mut server = Endpoint::server(
            RecordingTransport::default(),
            EndpointConfig::default(),
            [11; 32],
        )
        .unwrap();
        server.transport.received.push_back(ReceivedDatagram {
            source: address(192, 0, 2, 1, 40_000),
            bytes: vec![0; packet::DATAGRAM_BYTES + 1],
            fail: false,
        });
        assert!(server.poll(0).is_empty());
        assert_eq!(server.peer_count(), 0);
    }

    /// #267, #268: a full lane refuses the send with `WouldBlock`; the peer
    /// stays connected, nothing is announced, its queued messages still go
    /// out, and every other lane still admits — the lane bounds of
    /// netcode.md 11 are per lane. A global ceiling refuses every lane.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_full_lane_refuses_alone_and_a_global_ceiling_refuses_every_lane() {
        let (mut server, _, _) = connected_server(EndpointConfig::default());
        for _ in 0..crate::DEFAULT_LANE_OUTBOUND_MESSAGES {
            server.send(1, Delivery::RELIABLE_ORDERED, b"").unwrap();
        }
        assert_eq!(
            server.send(1, Delivery::RELIABLE_ORDERED, b"refused"),
            Err(SendError::WouldBlock)
        );
        assert_eq!(server.capacity(1, Lane::DEFAULT).messages, 0);
        for index in 1..RELIABLE_LANES as u8 {
            assert!(server.capacity(1, lane(index)).messages > 0);
            server
                .send(1, Delivery::Reliable(lane(index)), b"other lane")
                .expect("a full lane leaves the others admitting");
        }
        assert_eq!(server.peer_count(), 1);
        assert!(server.poll(2).is_empty(), "no disconnect is announced");
        server.flush(3);
        assert!(
            server
                .transport
                .sent
                .iter()
                .any(|datagram| reliable_payload(datagram).is_some()),
            "the accepted backlog still flushes"
        );

        let config = EndpointConfig {
            global_reliable_outbound_messages: 1,
            ..EndpointConfig::default()
        };
        let (mut server, _, _) = connected_server(config);
        let long = vec![7; 3 * packet::MAX_RELIABLE_ITEM_PAYLOAD];
        server
            .send(1, Delivery::RELIABLE_ORDERED, &long)
            .expect("a multi-fragment message is one message");
        for index in 0..RELIABLE_LANES as u8 {
            assert_eq!(
                server.send(1, Delivery::Reliable(lane(index)), b"x"),
                Err(SendError::WouldBlock)
            );
        }
        assert_eq!(server.peer_count(), 1);
    }

    /// #267: a global ceiling filled by one peer's backlog refuses another
    /// peer's send with `WouldBlock` and closes nobody; once the backlog is
    /// acknowledged the refused send succeeds.
    #[wasm_bindgen_test(unsupported = test)]
    fn global_outbound_saturation_closes_no_peer_and_recovers_after_acks() {
        let config = EndpointConfig {
            global_reliable_outbound_messages: 4,
            ..EndpointConfig::default()
        };
        let (mut server, source, nonces) = connected_server(config);
        let second_source = address(192, 0, 2, 91, 40_001);
        request(&mut server, second_source, 66);
        assert!(server.poll(2).is_empty());
        let second_nonces = challenge_for(&server, second_source, 66);
        confirm(&mut server, second_source, second_nonces);
        assert_eq!(server.poll(3), vec![EndpointEvent::Connected { peer: 2 }]);

        for _ in 0..4 {
            server
                .send(1, Delivery::RELIABLE_ORDERED, b"backlog")
                .unwrap();
        }
        assert_eq!(
            server.send(2, Delivery::RELIABLE_ORDERED, b"healthy"),
            Err(SendError::WouldBlock)
        );
        assert!(server.poll(4).is_empty(), "no peer is closed");
        assert_eq!(server.peer_count(), 2);

        server.flush(5);
        server.transport.receive_ack(source, nonces, 4);
        assert!(server.poll(6).is_empty());
        server
            .send(2, Delivery::RELIABLE_ORDERED, b"healthy")
            .expect("the acknowledged backlog returned the allowance");
    }

    /// Acknowledgements of every reliable fragment sent to `destination`,
    /// per lane, read off the wire.
    #[cfg(not(target_arch = "wasm32"))]
    fn ack_everything_sent(
        endpoint: &Endpoint<RecordingTransport>,
        destination: SocketAddr,
    ) -> packet::Acks {
        let mut acks = [None; RELIABLE_LANES];
        for datagram in &endpoint.transport.sent {
            if datagram.destination != destination {
                continue;
            }
            let Some(Parsed::Payload { items, .. }) = packet::parse(&datagram.bytes, MAGIC) else {
                continue;
            };
            for item in items {
                if let Item::Reliable { lane, sequence, .. } = item {
                    let next = sequence.wrapping_add(1);
                    let ack: &mut Option<packet::Ack> = &mut acks[lane.index()];
                    if ack.is_none_or(|ack| super::super::sequence::newer(next, ack.next)) {
                        *ack = Some(packet::Ack {
                            next,
                            bits: 0,
                            held: false,
                        });
                    }
                }
            }
        }
        acks
    }

    /// Defect (#267, #268, #269): a capacity report that disagrees with
    /// admission (a forgotten lane or global bound, the one-message rule in
    /// one and not the other, a cap other than the configured one, a
    /// maintained counter that drifts from what is held as fragments are
    /// acknowledged, an off-by-one at a cap), or a refused send that still
    /// closes a peer. Oracle: `send`, the atomic admission path, over random
    /// sends of up to the configured cap on random lanes whose byte bounds
    /// are often below it, flushes and wire-derived acks on two peers
    /// sharing small global ceilings: the send succeeds exactly when the
    /// capacity read just before it says the payload fits, and a refusal is
    /// `WouldBlock` with both peers still connected.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn capacity_predicts_admission_across_lane_and_global_bounds() {
        use crate::proptest_support::check;
        use proptest::prelude::*;

        #[derive(Clone, Debug)]
        enum Op {
            Send(u64, u8, usize),
            Flush,
            Ack(u64),
        }
        const CAP: usize = 128 * 1024;
        let fragment = packet::MAX_RELIABLE_ITEM_PAYLOAD;
        let length = prop_oneof![
            Just(0),
            Just(1),
            Just(fragment),
            Just(fragment + 1),
            Just(2 * fragment + 1),
            Just(CAP),
            0..=CAP,
        ];
        let op = prop_oneof![
            6 => (1..=2_u64, 0..RELIABLE_LANES as u8, length)
                .prop_map(|(peer, lane, len)| Op::Send(peer, lane, len)),
            2 => Just(Op::Flush),
            1 => (1..=2_u64).prop_map(Op::Ack),
        ];
        let strategy = (
            1..=300_usize,
            CAP..=1_200_000_usize,
            prop::array::uniform4(1..=2 * CAP),
            prop::collection::vec(op, 1..300),
        );
        check(strategy, |(messages, bytes, lane_bytes, ops)| {
            let mut config = EndpointConfig {
                global_reliable_outbound_messages: messages,
                global_reliable_outbound_bytes: bytes,
                ..EndpointConfig::default()
            };
            config.reliable.max_message_bytes = CAP;
            for (lane, bytes) in config.reliable.lanes.iter_mut().zip(lane_bytes) {
                lane.outbound_bytes = bytes;
            }
            let (mut server, first_source, first_nonces) = connected_server(config);
            let second_source = address(192, 0, 2, 91, 40_001);
            request(&mut server, second_source, 66);
            assert!(server.poll(2).is_empty());
            let second_nonces = challenge_for(&server, second_source, 66);
            confirm(&mut server, second_source, second_nonces);
            assert_eq!(server.poll(3), vec![EndpointEvent::Connected { peer: 2 }]);
            let mut now = 3;
            for op in ops {
                match op {
                    Op::Send(peer, index, len) => {
                        let capacity = server.capacity(peer, lane(index));
                        let fits = capacity.messages >= 1 && capacity.bytes >= len;
                        let result =
                            server.send(peer, Delivery::Reliable(lane(index)), &vec![3; len]);
                        prop_assert_eq!(result.is_ok(), fits, "{:?} for {} bytes", capacity, len);
                        if result.is_err() {
                            prop_assert_eq!(result, Err(SendError::WouldBlock));
                        }
                        prop_assert_eq!(server.peer_count(), 2);
                    }
                    Op::Flush => {
                        now += 1;
                        server.flush(now);
                    }
                    Op::Ack(peer) => {
                        let (source, nonces) = if peer == 1 {
                            (first_source, first_nonces)
                        } else {
                            (second_source, second_nonces)
                        };
                        let acks = ack_everything_sent(&server, source);
                        server.transport.receive_acks(source, nonces, &acks);
                        now += 1;
                        prop_assert!(server.poll(now).is_empty());
                    }
                }
            }
            Ok(())
        });
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn inbound_global_overflow_cleans_peer_without_partial_delivery() {
        let mut config = EndpointConfig {
            global_reliable_inbound_bytes: 4,
            ..EndpointConfig::default()
        };
        config.reliable.max_message_bytes = 4;
        let (mut server, source, nonces) = connected_server(config);
        let mut bytes = Vec::new();
        packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
        // Two partial messages retain five bytes between them.
        packet::push_reliable(
            &mut bytes,
            Lane::DEFAULT,
            0,
            Fragment::First { total: 3 },
            b"ab",
        );
        packet::push_reliable(&mut bytes, lane(1), 0, Fragment::First { total: 4 }, b"abc");
        server.transport.received.push_back(ReceivedDatagram {
            source,
            bytes,
            fail: false,
        });

        assert!(server.poll(2).is_empty());
        assert_eq!(server.peer_count(), 0);
        assert_eq!(
            server.poll(3),
            vec![EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::InboundOverflow,
            }]
        );
    }

    /// #268, #269: a first fragment declaring more than the configured
    /// message cap closes the peer as a protocol violation when it arrives,
    /// before anything is buffered, and a run of fragments overrunning its
    /// declared total does too; neither delivers anything. A total of the
    /// cap itself, past the default cap, waits for the rest of its message.
    #[wasm_bindgen_test(unsupported = test)]
    fn over_cap_or_overrun_totals_close_the_peer_without_delivery() {
        const CAP: u32 = 1 << 20;
        let mut config = EndpointConfig::default();
        config.reliable.max_message_bytes = CAP as usize;
        let datagram = |nonces, fragments: &[(Fragment, &[u8])]| {
            let mut bytes = Vec::new();
            packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
            packet::push_reliable(&mut bytes, lane(1), 0, Fragment::Whole, b"must-not-deliver");
            for (sequence, (fragment, payload)) in (0..).zip(fragments) {
                packet::push_reliable(&mut bytes, lane(2), sequence, *fragment, payload);
            }
            bytes
        };

        let (mut server, source, nonces) = connected_server(config.clone());
        let bytes = datagram(nonces, &[(Fragment::First { total: CAP }, b"ab")]);
        server.transport.received.push_back(ReceivedDatagram {
            source,
            bytes,
            fail: false,
        });
        assert_eq!(server.poll(4).len(), 1, "only the whole message");
        assert_eq!(server.peer_count(), 1);

        let overrun: [(Fragment, &[u8]); 3] = [
            (Fragment::First { total: 4 }, b"ab"),
            (Fragment::Middle, b"c"),
            (Fragment::Middle, b"d"),
        ];
        for fragments in [
            &[(Fragment::First { total: CAP + 1 }, b"ab".as_slice())][..],
            &overrun,
        ] {
            let (mut server, source, nonces) = connected_server(config.clone());
            let bytes = datagram(nonces, fragments);
            server.transport.received.push_back(ReceivedDatagram {
                source,
                bytes,
                fail: false,
            });

            assert!(server.poll(4).is_empty());
            assert_eq!(server.peer_count(), 0);
            assert_eq!(
                server.inbound_retained, 0,
                "the peer's partial bytes went with it"
            );
            assert_eq!(
                server.poll(5),
                vec![EndpointEvent::Disconnected {
                    peer: 1,
                    reason: DisconnectReason::ProtocolViolation,
                }]
            );
        }
    }

    /// #268 (design §11–12): an unreliable payload over
    /// `MAX_UNRELIABLE_BYTES` is too large and a full unreliable lane queue
    /// refuses with `WouldBlock`; the peer stays connected, other lanes and
    /// the reliable allowance still admit, and every accepted message goes
    /// on the wire exactly once, however many flushes follow.
    #[wasm_bindgen_test(unsupported = test)]
    fn unreliable_admission_refuses_whole_and_sends_each_message_once() {
        let (mut server, _, _) = connected_server(EndpointConfig::default());
        let unreliable = Delivery::Unreliable(lane(2));
        assert_eq!(
            server.send(1, unreliable, &[0; crate::MAX_UNRELIABLE_BYTES + 1]),
            Err(SendError::PayloadTooLarge)
        );
        let accepted = crate::DEFAULT_LANE_UNRELIABLE_MESSAGES;
        for index in 0..accepted {
            server
                .send(1, unreliable, &u32::try_from(index).unwrap().to_le_bytes())
                .expect("within the unreliable queue");
        }
        assert_eq!(server.send(1, unreliable, b"x"), Err(SendError::WouldBlock));
        server
            .send(1, Delivery::Unreliable(lane(3)), b"other lane")
            .expect("another lane's queue admits");
        server
            .send(1, Delivery::Reliable(lane(2)), b"reliable")
            .expect("the reliable allowance is separate");
        assert!(server.poll(2).is_empty(), "no disconnect is announced");
        assert_eq!(server.peer_count(), 1);

        for now in [3, 4, 5, 500, 1_000, 2_000] {
            server.flush(now);
        }
        let mut sent: Vec<u32> = server
            .transport
            .sent
            .iter()
            .filter_map(|datagram| match packet::parse(&datagram.bytes, MAGIC)? {
                Parsed::Payload { items, .. } => Some(items.collect::<Vec<_>>()),
                Parsed::Control { .. } => None,
            })
            .flatten()
            .filter_map(|item| match item {
                Item::Unreliable {
                    lane: got, payload, ..
                } if got == lane(2) => Some(u32::from_le_bytes(payload.try_into().unwrap())),
                _ => None,
            })
            .collect();
        sent.sort_unstable();
        let expected = u32::try_from(accepted).unwrap();
        assert_eq!(sent, (0..expected).collect::<Vec<_>>());
        server
            .send(1, unreliable, b"room again")
            .expect("sent messages leave the queue");
    }

    /// #268 (netcode.md 14): within one lane a new reliable fragment and an
    /// unreliable message take turns, so neither waits behind more than one
    /// of the other. Oracle: that bound, read off the wire order of one
    /// flush that carries a lane's reliable backlog and its unreliable
    /// queue.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_lane_alternates_new_reliable_fragments_and_unreliable_messages() {
        let (mut server, _, _) = connected_server(EndpointConfig::default());
        for _ in 0..3 {
            server
                .send(
                    1,
                    Delivery::Reliable(lane(2)),
                    &[1; 3 * packet::MAX_RELIABLE_ITEM_PAYLOAD],
                )
                .unwrap();
        }
        for index in 0..4u8 {
            server
                .send(1, Delivery::Unreliable(lane(2)), &[index])
                .unwrap();
        }
        server.flush(3);
        let order: Vec<bool> = wire_items(&server)
            .iter()
            .map(|item| matches!(item, Item::Unreliable { .. }))
            .collect();
        assert_eq!(order.iter().filter(|&&unreliable| unreliable).count(), 4);
        let last_unreliable = order.iter().rposition(|&unreliable| unreliable).unwrap();
        let mut reliable_run = 0;
        for &unreliable in &order[..last_unreliable] {
            reliable_run = if unreliable { 0 } else { reliable_run + 1 };
            assert!(
                reliable_run <= 1,
                "{order:?}: two reliable fragments before a waiting unreliable message"
            );
        }
    }

    /// #268 (design §11): a network duplicate of an unreliable datagram is
    /// delivered once, and an earlier message that arrives after it still
    /// arrives. Oracle: at most once per sent message, no order promised.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_duplicated_unreliable_datagram_is_delivered_once() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        let datagram = |sequence: u16, payload: &[u8]| {
            let mut bytes = Vec::new();
            packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
            packet::push_unreliable(&mut bytes, lane(1), sequence, payload);
            ReceivedDatagram {
                source,
                bytes,
                fail: false,
            }
        };
        for (sequence, payload) in [(5, b"five"), (5, b"five"), (4, b"four"), (5, b"five")] {
            server
                .transport
                .received
                .push_back(datagram(sequence, payload));
        }
        let message = |payload: &[u8]| EndpointEvent::Message {
            peer: 1,
            delivery: Delivery::Unreliable(lane(1)),
            payload: payload.to_vec(),
        };
        assert_eq!(server.poll(2), vec![message(b"five"), message(b"four")]);
    }

    /// #268 (netcode.md 12): a maximal latest-state datagram has room for
    /// one lane's acknowledgement; the other lanes that owe one get it in
    /// the acknowledgement datagram of the same flush, and no datagram
    /// exceeds `MAX_DATAGRAM_BYTES`.
    #[wasm_bindgen_test(unsupported = test)]
    fn acks_that_do_not_fit_beside_latest_state_follow_in_the_same_flush() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        let mut bytes = Vec::new();
        packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
        for index in [0, 1, 3] {
            packet::push_reliable(&mut bytes, lane(index), 0, Fragment::Whole, &[index]);
        }
        server.transport.received.push_back(ReceivedDatagram {
            source,
            bytes,
            fail: false,
        });
        assert_eq!(server.poll(2).len(), 3);
        server
            .send(
                1,
                Delivery::LatestState,
                &[9; crate::MAX_LATEST_STATE_BYTES],
            )
            .unwrap();
        server.flush(3);
        let mut acked = [false; RELIABLE_LANES];
        let mut latest = 0;
        for datagram in &server.transport.sent {
            assert!(datagram.bytes.len() <= packet::DATAGRAM_BYTES);
            let Some(Parsed::Payload { acks, items, .. }) = packet::parse(&datagram.bytes, MAGIC)
            else {
                panic!("expected payload datagrams");
            };
            for (lane, ack) in acks.iter().enumerate() {
                if let Some(ack) = ack {
                    assert_eq!(
                        *ack,
                        packet::Ack {
                            next: 1,
                            bits: 0,
                            held: false,
                        },
                        "lane {lane}"
                    );
                    acked[lane] = true;
                }
            }
            latest += items.count();
        }
        assert_eq!(latest, 1, "the state went out once");
        assert_eq!(acked, [true, true, false, true]);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn malformed_item_suffix_disconnects_without_delivering_valid_prefix() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        let mut bytes = Vec::new();
        packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
        packet::push_reliable(
            &mut bytes,
            Lane::DEFAULT,
            0,
            Fragment::Whole,
            b"must-not-deliver",
        );
        bytes.extend_from_slice(&[99, 0, 0, 0, 0]);
        server.transport.received.push_back(ReceivedDatagram {
            source,
            bytes,
            fail: false,
        });

        assert!(server.poll(6).is_empty());
        assert_eq!(server.peer_count(), 0);
        assert_eq!(
            server.poll(7),
            vec![EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::ProtocolViolation,
            }]
        );
    }

    /// Defect (#614): a server that ends a violating peer with a single
    /// disconnect, so when that datagram is lost the client keeps the
    /// connection until `timeout_ms`. Oracle: the client reports
    /// `Disconnected { Peer }` at its next poll although the server's first
    /// disconnect is lost.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_violation_disconnect_reaches_the_remote_when_one_datagram_is_lost() {
        let (server_addr, client_addr) =
            (address(192, 0, 2, 1, 7_000), address(192, 0, 2, 2, 40_000));
        let config = EndpointConfig::default();
        let mut server =
            Endpoint::server(RecordingTransport::default(), config.clone(), [19; 32]).unwrap();
        let mut client = Endpoint::client(RecordingTransport::default(), config).unwrap();
        let peer = client.start_connect(server_addr, 0, 33).unwrap();
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert!(server.poll(1).is_empty());
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert!(client.poll(1).is_empty());
        ferry(&mut client, client_addr, &mut server, server_addr, |_| {
            false
        });
        assert_eq!(server.poll(2), [EndpointEvent::Connected { peer: 1 }]);
        ferry(&mut server, server_addr, &mut client, client_addr, |_| {
            false
        });
        assert_eq!(client.poll(2), [EndpointEvent::Connected { peer }]);

        let mut bytes = Vec::new();
        packet::begin_payload(
            &mut bytes,
            MAGIC,
            client.peers[&peer].nonces,
            &[None; RELIABLE_LANES],
        );
        bytes.extend_from_slice(&[99, 0, 0, 0, 0]);
        server.transport.received.push_back(ReceivedDatagram {
            source: client_addr,
            bytes,
            fail: false,
        });
        assert!(server.poll(3).is_empty());
        assert_eq!(
            server.poll(4),
            [EndpointEvent::Disconnected {
                peer: 1,
                reason: DisconnectReason::ProtocolViolation,
            }]
        );
        ferry(
            &mut server,
            server_addr,
            &mut client,
            client_addr,
            first_disconnect(),
        );
        assert_eq!(
            client.poll(5),
            [EndpointEvent::Disconnected {
                peer,
                reason: DisconnectReason::Peer,
            }]
        );
        assert_eq!(client.peer_count(), 0);
    }

    /// Defect: items sent one per datagram, a datagram closed while the next
    /// item still fits, an item lost or repeated by packing, an owed
    /// acknowledgement left out, or a datagram past the limit. Oracle: the
    /// version-3 layout (netcode.md 12) — a 21-byte header (magic 3, version
    /// 1, kind 1, two 8-byte nonces), 6 bytes per acknowledgement and 5 per
    /// item header — so 30 reliable and 90 unreliable twenty-byte messages
    /// (the reliable ones within the lane's window) and a 40-byte latest
    /// state beside two lanes' acknowledgements fill ceil(3,045 / 1,167) = 3
    /// datagrams of at most 1,200 bytes; items this small leave less than
    /// one item's slack in each.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_flush_packs_small_items_into_as_few_datagrams_as_fit() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        // The peer sends on lanes 0 and 3, so every datagram back carries
        // both acknowledgements.
        let mut bytes = Vec::new();
        packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
        for index in [0, 3] {
            packet::push_reliable(&mut bytes, lane(index), 0, Fragment::Whole, b"in");
        }
        server.transport.received.push_back(ReceivedDatagram {
            source,
            bytes,
            fail: false,
        });
        assert_eq!(server.poll(2).len(), 2);

        server.send(1, Delivery::LatestState, &[9; 40]).unwrap();
        for index in 0..90u8 {
            if index < 30 {
                server
                    .send(1, Delivery::Reliable(lane(0)), &[index; 20])
                    .unwrap();
            }
            server
                .send(1, Delivery::Unreliable(lane(1)), &[index; 20])
                .unwrap();
        }
        server.flush(3);

        let (header, ack, item): (usize, usize, usize) = (21, 6, 5);
        let total = item + 40 + 120 * (item + 20);
        let room = 1_200 - header - 2 * ack;
        assert_eq!(server.transport.sent.len(), total.div_ceil(room));
        let (mut reliable, mut unreliable, mut latest) = (Vec::new(), Vec::new(), 0);
        for datagram in &server.transport.sent {
            assert!(datagram.bytes.len() <= 1_200);
            let Some(Parsed::Payload { acks, items, .. }) = packet::parse(&datagram.bytes, MAGIC)
            else {
                panic!("expected payload datagrams");
            };
            assert!(acks[0].is_some() && acks[3].is_some(), "{acks:?}");
            for item in items {
                match item {
                    Item::Reliable {
                        lane: got,
                        fragment: Fragment::Whole,
                        payload,
                        ..
                    } if got == lane(0) => reliable.push(payload[0]),
                    Item::Unreliable {
                        lane: got, payload, ..
                    } if got == lane(1) => unreliable.push(payload[0]),
                    Item::Latest { payload, .. } if payload == [9; 40] => latest += 1,
                    other => panic!("unexpected {other:?}"),
                }
            }
        }
        reliable.sort_unstable();
        unreliable.sort_unstable();
        assert_eq!(
            (reliable, unreliable, latest),
            ((0..30).collect(), (0..90).collect(), 1)
        );
    }

    /// Defect: newest-wins state starved behind a lane backlog that takes
    /// the whole datagram budget. Oracle: netcode.md 14 — the state queued
    /// before a flush goes out in it — with a budget of two datagrams and a
    /// reliable backlog of eight full fragments.
    #[wasm_bindgen_test(unsupported = test)]
    fn latest_state_goes_out_in_every_flush_however_full_the_lanes() {
        let (mut server, _, _) = connected_server(EndpointConfig {
            max_packets_per_peer_flush: 2,
            ..EndpointConfig::default()
        });
        server
            .send(
                1,
                Delivery::RELIABLE_ORDERED,
                &[1; 8 * packet::MAX_RELIABLE_ITEM_PAYLOAD],
            )
            .unwrap();
        for tick in 0..3u8 {
            server.send(1, Delivery::LatestState, &[tick; 600]).unwrap();
            server.transport.sent.clear();
            server.flush(10 + u64::from(tick));
            assert_eq!(server.transport.sent.len(), 2);
            let latest: Vec<u8> = wire_items(&server)
                .into_iter()
                .filter_map(|item| match item {
                    Item::Latest { payload, .. } => Some(payload[0]),
                    _ => None,
                })
                .collect();
            assert_eq!(latest, [tick]);
        }
    }

    /// Defect: packing that sends a fragment twice in one flush (one taken
    /// but not yet marked sent still counting as due), puts a lane's new
    /// fragments before its due retransmissions, or retransmits before the
    /// timeout. Oracle: netcode.md 14 (within a lane due retransmissions go
    /// first) and the 200 ms retransmission timeout a lane uses before any
    /// round trip is measured: nothing goes at 209 ms, and at 210 ms the
    /// three fragments sent at 10 ms go again, oldest first, before the
    /// three queued since, each once.
    #[wasm_bindgen_test(unsupported = test)]
    fn due_retransmissions_lead_their_lane_and_go_once_per_flush() {
        let (mut server, _, _) = connected_server(EndpointConfig::default());
        let sequences = |server: &Endpoint<RecordingTransport>| -> Vec<u16> {
            wire_items(server)
                .into_iter()
                .filter_map(|item| match item {
                    Item::Reliable { sequence, .. } => Some(sequence),
                    _ => None,
                })
                .collect()
        };
        for index in 0..3u8 {
            server
                .send(1, Delivery::RELIABLE_ORDERED, &[index])
                .unwrap();
        }
        server.flush(10);
        assert_eq!(sequences(&server), [0, 1, 2]);
        for index in 3..6u8 {
            server
                .send(1, Delivery::RELIABLE_ORDERED, &[index])
                .unwrap();
        }
        server.transport.sent.clear();
        server.flush(209);
        // The three new fragments went at 209 ms; none was due yet.
        assert_eq!(sequences(&server), [3, 4, 5]);
        for index in 6..9u8 {
            server
                .send(1, Delivery::RELIABLE_ORDERED, &[index])
                .unwrap();
        }
        server.transport.sent.clear();
        server.flush(210);
        assert_eq!(sequences(&server), [0, 1, 2, 6, 7, 8]);
    }

    /// Defect: an arrival acknowledged once only, so a peer whose whole
    /// window rode one datagram waits for its retransmission timeout when
    /// that acknowledgement is lost, or one acknowledged in every flush for
    /// ever. Oracle: netcode.md 12 — a lane acknowledges an arrival in the
    /// next two flushes — on a server with nothing else to send.
    #[wasm_bindgen_test(unsupported = test)]
    fn an_arrival_is_acknowledged_in_the_next_two_flushes() {
        let (mut server, source, nonces) = connected_server(EndpointConfig::default());
        let mut bytes = Vec::new();
        packet::begin_payload(&mut bytes, MAGIC, nonces, &[None; RELIABLE_LANES]);
        packet::push_reliable(&mut bytes, lane(2), 0, Fragment::Whole, b"x");
        server.transport.received.push_back(ReceivedDatagram {
            source,
            bytes,
            fail: false,
        });
        assert_eq!(server.poll(2).len(), 1);
        let mut acknowledged = Vec::new();
        for now in 3..7 {
            server.transport.sent.clear();
            server.flush(now);
            acknowledged.push(
                server
                    .transport
                    .sent
                    .iter()
                    .filter(|datagram| {
                        matches!(
                            packet::parse(&datagram.bytes, MAGIC),
                            Some(Parsed::Payload { acks, .. })
                                if acks[2]
                                    == Some(packet::Ack {
                                        next: 1,
                                        bits: 0,
                                        held: false,
                                    })
                        )
                    })
                    .count(),
            );
        }
        assert_eq!(acknowledged, [1, 1, 0, 0]);
    }
}

#[cfg(test)]
mod send_tests;
