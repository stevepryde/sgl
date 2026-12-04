//! Native nonblocking UDP sockets polled on the caller's thread.

use std::io;
use std::net::SocketAddr;

use super::session::server_events;
use super::{DatagramTransport, Endpoint, EndpointConfig, EndpointEvent};
use crate::{
    ClientEvent, ClientIo, ConnectionId, Delivery, DisconnectReason, Lane, ReliableCapacity,
    RttEstimate, SendError, ServerEvent, ServerIo,
};

/// Nonblocking UDP socket used by the clockless endpoint.
#[derive(Debug)]
pub struct UdpSocketTransport {
    /// A mio socket so [`ThreadedUdpServer`](super::ThreadedUdpServer)'s
    /// worker can wait on its readiness; a caller-polled endpoint only
    /// sends and receives on it.
    socket: mio::net::UdpSocket,
    /// The last receive found the socket empty. Readiness is reported once
    /// per arrival, so a worker waits for the next only then.
    drained: bool,
}

impl UdpSocketTransport {
    pub fn bind(addr: SocketAddr) -> io::Result<Self> {
        let socket = std::net::UdpSocket::bind(addr)?;
        socket.set_nonblocking(true)?;
        Ok(Self {
            socket: mio::net::UdpSocket::from_std(socket),
            drained: false,
        })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.socket.local_addr()
    }

    /// Reports the socket's read readiness to `registry` under `token`.
    pub(super) fn register(
        &mut self,
        registry: &mio::Registry,
        token: mio::Token,
    ) -> io::Result<()> {
        registry.register(&mut self.socket, token, mio::Interest::READABLE)
    }

    /// Whether the last receive found the socket empty, so its next
    /// datagram raises readiness again.
    pub(super) const fn drained(&self) -> bool {
        self.drained
    }
}

impl DatagramTransport for UdpSocketTransport {
    fn send(&mut self, destination: SocketAddr, payload: &[u8], _now_ms: u64) -> io::Result<()> {
        self.socket
            .send_to(payload, destination)
            .map(|_| ())
            .map_err(normalize_send_error)
    }

    /// Only `WouldBlock` means the socket is empty. Any other error (on
    /// Windows, `WSAEMSGSIZE` for an oversized datagram or `WSAECONNRESET`
    /// for an ICMP port-unreachable) concerns one datagram and is returned
    /// for the endpoint to skip.
    fn receive(
        &mut self,
        output: &mut [u8],
        _now_ms: u64,
    ) -> io::Result<Option<(usize, SocketAddr)>> {
        let received = match self.socket.recv_from(output) {
            Ok(received) => Ok(Some(received)),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(error),
        };
        self.drained = matches!(received, Ok(None));
        received
    }
}

// ENOBUFS is not classified by std::io::ErrorKind. Keep these ABI values
// local to the native transport, so custom transports report WouldBlock.
// Darwin/BSD errno.h, Linux asm errno headers, and Winsock WSAENOBUFS.
pub(super) fn normalize_send_error(error: io::Error) -> io::Error {
    let code = error.raw_os_error();
    let no_buffers = if cfg!(windows) {
        code == Some(10_055)
    } else if cfg!(any(
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly"
    )) {
        code == Some(55)
    } else if cfg!(any(target_os = "linux", target_os = "android")) {
        let errno = if cfg!(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "mips32r6",
            target_arch = "mips64r6"
        )) {
            132
        } else if cfg!(any(target_arch = "sparc", target_arch = "sparc64")) {
            55
        } else {
            105
        };
        code == Some(errno)
    } else {
        false
    };
    if no_buffers {
        io::Error::new(io::ErrorKind::WouldBlock, error)
    } else {
        error
    }
}

/// Native server wrapper around the generic endpoint.
pub struct UdpServer {
    endpoint: Endpoint<UdpSocketTransport>,
}

impl UdpServer {
    pub fn bind(address: SocketAddr, endpoint_config: EndpointConfig) -> io::Result<Self> {
        Self::over(UdpSocketTransport::bind(address)?, endpoint_config)
    }

    /// [`Self::bind`] over a socket already bound.
    pub(super) fn over(
        transport: UdpSocketTransport,
        endpoint_config: EndpointConfig,
    ) -> io::Result<Self> {
        let mut key = [0_u8; 32];
        getrandom::fill(&mut key).map_err(|error| io::Error::other(error.to_string()))?;
        Self::over_with_key(transport, endpoint_config, key)
    }

    pub fn bind_with_key(
        address: SocketAddr,
        endpoint_config: EndpointConfig,
        cookie_key: [u8; 32],
    ) -> io::Result<Self> {
        Self::over_with_key(
            UdpSocketTransport::bind(address)?,
            endpoint_config,
            cookie_key,
        )
    }

    fn over_with_key(
        transport: UdpSocketTransport,
        endpoint_config: EndpointConfig,
        cookie_key: [u8; 32],
    ) -> io::Result<Self> {
        Ok(Self {
            endpoint: Endpoint::server(transport, endpoint_config, cookie_key)
                .map_err(io::Error::other)?,
        })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.endpoint.transport().local_addr()
    }

    pub(crate) const fn endpoint(&self) -> &Endpoint<UdpSocketTransport> {
        &self.endpoint
    }

    pub(crate) const fn endpoint_mut(&mut self) -> &mut Endpoint<UdpSocketTransport> {
        &mut self.endpoint
    }
}

impl ServerIo for UdpServer {
    fn poll(&mut self, now_ms: u64) -> Vec<ServerEvent> {
        server_events(self.endpoint.poll(now_ms))
    }

    fn send(
        &mut self,
        conn: ConnectionId,
        delivery: Delivery,
        payload: &[u8],
    ) -> Result<(), SendError> {
        self.endpoint.send(conn.raw(), delivery, payload)
    }

    fn capacity(&self, conn: ConnectionId, lane: Lane) -> ReliableCapacity {
        self.endpoint.capacity(conn.raw(), lane)
    }

    fn flush(&mut self, now_ms: u64) {
        self.endpoint.flush(now_ms);
    }

    fn disconnect(&mut self, conn: ConnectionId, now_ms: u64) {
        self.endpoint.disconnect(conn.raw(), now_ms);
    }

    fn stop_admission(&mut self) {
        self.endpoint.stop_admission();
    }
}

/// Native single-server client wrapper.
pub struct UdpClient {
    endpoint: Endpoint<UdpSocketTransport>,
    peer: u64,
}

impl UdpClient {
    pub fn connect(
        server: SocketAddr,
        endpoint_config: EndpointConfig,
        now_ms: u64,
    ) -> io::Result<Self> {
        let mut nonce = [0_u8; 8];
        getrandom::fill(&mut nonce).map_err(|error| io::Error::other(error.to_string()))?;
        let nonce = u64::from_le_bytes(nonce).max(1);
        Self::connect_with_nonce(server, endpoint_config, now_ms, nonce)
    }

    pub fn connect_with_nonce(
        server: SocketAddr,
        endpoint_config: EndpointConfig,
        now_ms: u64,
        nonce: u64,
    ) -> io::Result<Self> {
        let bind = if server.is_ipv4() {
            SocketAddr::from(([0, 0, 0, 0], 0))
        } else {
            SocketAddr::from(([0_u16; 8], 0))
        };
        let transport = UdpSocketTransport::bind(bind)?;
        let mut endpoint =
            Endpoint::client(transport, endpoint_config).map_err(io::Error::other)?;
        let peer = endpoint
            .start_connect(server, now_ms, nonce)
            .map_err(io::Error::other)?;
        Ok(Self { endpoint, peer })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.endpoint.transport().local_addr()
    }
}

impl ClientIo for UdpClient {
    fn poll(&mut self, now_ms: u64) -> Vec<ClientEvent> {
        self.endpoint
            .poll(now_ms)
            .into_iter()
            .filter_map(|event| match event {
                EndpointEvent::Connected { peer } if peer == self.peer => {
                    Some(ClientEvent::Connected)
                }
                EndpointEvent::Message {
                    peer,
                    delivery,
                    payload,
                } if peer == self.peer => Some(ClientEvent::Message { delivery, payload }),
                EndpointEvent::Denied { peer, reason } if peer == self.peer => {
                    Some(ClientEvent::Denied { reason })
                }
                EndpointEvent::Disconnected { peer, reason } if peer == self.peer => {
                    Some(ClientEvent::Disconnected { reason })
                }
                _ => None,
            })
            .collect()
    }

    fn send(&mut self, delivery: Delivery, payload: &[u8]) -> Result<(), SendError> {
        self.endpoint.send(self.peer, delivery, payload)
    }

    fn capacity(&self, lane: Lane) -> ReliableCapacity {
        self.endpoint.capacity(self.peer, lane)
    }

    fn flush(&mut self, now_ms: u64) {
        self.endpoint.flush(now_ms);
    }

    fn disconnect(&mut self, now_ms: u64) {
        self.endpoint.disconnect(self.peer, now_ms);
    }

    fn rtt(&self) -> RttEstimate {
        self.endpoint.rtt(self.peer)
    }
}

const _: DisconnectReason = DisconnectReason::Transport;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loopback_round_trip_delivers_a_reliable_payload() {
        let mut server = UdpServer::bind_with_key(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            EndpointConfig::default(),
            [31; 32],
        )
        .unwrap();
        let mut client = UdpClient::connect_with_nonce(
            server.local_addr().unwrap(),
            EndpointConfig::default(),
            0,
            41,
        )
        .unwrap();

        let mut connection = None;
        for now in 0..200 {
            for event in server.poll(now) {
                if let ServerEvent::Connected { conn } = event {
                    connection = Some(conn);
                }
            }
            client.poll(now);
            server.flush(now);
            client.flush(now);
            if connection.is_some() {
                break;
            }
        }
        let connection = connection.expect("loopback handshake completes");

        client
            .send(Delivery::RELIABLE_ORDERED, b"loopback")
            .unwrap();
        let mut delivered = false;
        for now in 200..400 {
            client.flush(now);
            delivered |= server.poll(now).iter().any(|event| {
                matches!(
                    event,
                    ServerEvent::Message {
                        conn,
                        delivery: Delivery::RELIABLE_ORDERED,
                        payload,
                    } if *conn == connection && payload == b"loopback"
                )
            });
            server.flush(now);
            client.poll(now);
            if delivered {
                break;
            }
        }
        assert!(delivered);
    }

    fn connected_pair() -> (UdpServer, UdpClient, ConnectionId) {
        let mut server = UdpServer::bind_with_key(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            EndpointConfig::default(),
            [51; 32],
        )
        .unwrap();
        let mut client = UdpClient::connect_with_nonce(
            server.local_addr().unwrap(),
            EndpointConfig::default(),
            0,
            61,
        )
        .unwrap();
        let mut connection = None;
        let mut client_connected = false;
        for now in 0..1_000 {
            for event in server.poll(now) {
                if let ServerEvent::Connected { conn } = event {
                    connection = Some(conn);
                }
            }
            client_connected |= client.poll(now).contains(&ClientEvent::Connected);
            server.flush(now);
            client.flush(now);
            if let Some(conn) = connection
                && client_connected
            {
                return (server, client, conn);
            }
        }
        panic!("loopback handshake did not complete");
    }

    // A real socket reports Peer before the 10 s timeout and a quitting client
    // releases its server slot. Socket close alone cannot provide this signal.
    #[test]
    fn dropping_a_caller_polled_server_notifies_its_client() {
        let (server, mut client, _) = connected_pair();
        drop(server);
        let mut events = Vec::new();
        for now in 1_000..1_100 {
            events.extend(client.poll(now));
        }
        assert_eq!(
            events,
            [ClientEvent::Disconnected {
                reason: DisconnectReason::Peer
            }]
        );
    }

    #[test]
    fn dropping_a_caller_polled_client_notifies_its_server() {
        let (mut server, client, conn) = connected_pair();
        drop(client);
        let mut events = Vec::new();
        for now in 1_000..1_100 {
            events.extend(server.poll(now));
        }
        assert_eq!(
            events,
            [ServerEvent::Disconnected {
                conn,
                reason: DisconnectReason::Peer
            }]
        );
        assert_eq!(server.endpoint.peer_count(), 0);
    }

    #[test]
    fn initial_timeout_disconnects_the_client() {
        let config = EndpointConfig {
            timeout_ms: 5,
            keepalive_ms: 1,
            handshake_retry_ms: 1,
            ..EndpointConfig::default()
        };
        let mut client =
            UdpClient::connect_with_nonce(SocketAddr::from(([127, 0, 0, 1], 9)), config, 0, 42)
                .unwrap();

        assert_eq!(
            client.poll(5),
            vec![ClientEvent::Disconnected {
                reason: DisconnectReason::TimedOut,
            }]
        );
        assert_eq!(
            client.send(Delivery::RELIABLE_ORDERED, b"after-timeout"),
            Err(SendError::Disconnected)
        );
    }
}
