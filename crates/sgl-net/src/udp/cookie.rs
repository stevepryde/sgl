use std::collections::BTreeSet;
use std::net::{IpAddr, SocketAddr};

const COOKIE_DOMAIN: &[u8] = b"udp-connect-cookie/v1";
pub(super) const COOKIE_EPOCH_MS: u64 = 5_000;
pub(super) const SOURCE_PREFIX_BUCKETS: usize = 64;

#[derive(Clone)]
pub(super) struct CookieKey([u8; 32]);

impl CookieKey {
    pub(super) const fn new(key: [u8; 32]) -> Self {
        Self(key)
    }

    pub(super) fn issue(&self, source: SocketAddr, client_nonce: u64, now_ms: u64) -> u64 {
        self.for_epoch(source, client_nonce, epoch(now_ms))
    }

    pub(super) fn validate(
        &self,
        source: SocketAddr,
        client_nonce: u64,
        cookie: u64,
        now_ms: u64,
    ) -> Option<u64> {
        if client_nonce == 0 || cookie == 0 {
            return None;
        }
        let current = epoch(now_ms);
        if self.for_epoch(source, client_nonce, current) == cookie {
            return Some(current);
        }
        let previous = current.checked_sub(1)?;
        (self.for_epoch(source, client_nonce, previous) == cookie).then_some(previous)
    }

    fn for_epoch(&self, source: SocketAddr, client_nonce: u64, epoch: u64) -> u64 {
        let mut hash = blake3::Hasher::new_keyed(&self.0);
        hash.update(COOKIE_DOMAIN);
        hash.update(&epoch.to_le_bytes());
        hash.update(&client_nonce.to_le_bytes());
        match source {
            SocketAddr::V4(source) => {
                hash.update(&[4]);
                hash.update(&source.ip().octets());
                hash.update(&source.port().to_le_bytes());
            }
            SocketAddr::V6(source) => {
                hash.update(&[6]);
                hash.update(&source.ip().octets());
                hash.update(&source.port().to_le_bytes());
                hash.update(&source.flowinfo().to_le_bytes());
                hash.update(&source.scope_id().to_le_bytes());
            }
        }
        let mut bytes = [0_u8; 8];
        bytes.copy_from_slice(&hash.finalize().as_bytes()[..8]);
        u64::from_le_bytes(bytes).max(1)
    }
}

const fn epoch(now_ms: u64) -> u64 {
    now_ms / COOKIE_EPOCH_MS
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourcePrefix {
    V4([u8; 3]),
    V6([u8; 8]),
}

impl From<SocketAddr> for SourcePrefix {
    fn from(source: SocketAddr) -> Self {
        // A dual-stack socket reports IPv4 clients as `::ffff:a.b.c.d`, whose
        // /64 is the same for every one of them; bucket those by their /24.
        let ip = match source.ip() {
            IpAddr::V6(ip) => ip.to_ipv4_mapped().map_or(IpAddr::V6(ip), IpAddr::V4),
            ip @ IpAddr::V4(_) => ip,
        };
        match ip {
            IpAddr::V4(ip) => {
                let octets = ip.octets();
                Self::V4([octets[0], octets[1], octets[2]])
            }
            IpAddr::V6(ip) => {
                let octets = ip.octets();
                Self::V6(octets[..8].try_into().expect("IPv6 /64 is eight bytes"))
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PrefixBucket {
    prefix: SourcePrefix,
    tokens: u16,
    last_refill_ms: u64,
    last_seen_ms: u64,
}

pub(super) struct ChallengeLimiter {
    buckets: [Option<PrefixBucket>; SOURCE_PREFIX_BUCKETS],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct VerifiedConfirm {
    source: SocketAddr,
    client_nonce: u64,
    cookie: u64,
}

/// Verified confirms by their cookie's epoch. A cookie validates in its own
/// epoch and the next, so a slot per epoch parity holds every confirm whose
/// cookie can still validate, and a slot is emptied only once its epoch's
/// cookies have expired. A slot holds one entry per verified handshake in its
/// epoch, each having cost a challenge round trip from its address, so its
/// growth is capped by the challenge rate (`challenge_responses_per_poll` and
/// the per-prefix buckets) over the epoch, not by a fixed size.
#[derive(Default)]
pub(super) struct ConfirmReplayCache {
    slots: [ReplayEpoch; 2],
}

#[derive(Default)]
struct ReplayEpoch {
    epoch: u64,
    confirms: BTreeSet<VerifiedConfirm>,
}

impl ConfirmReplayCache {
    pub(super) fn contains(
        &self,
        source: SocketAddr,
        client_nonce: u64,
        cookie: u64,
        cookie_epoch: u64,
    ) -> bool {
        let slot = &self.slots[slot_index(cookie_epoch)];
        slot.epoch == cookie_epoch
            && slot.confirms.contains(&VerifiedConfirm {
                source,
                client_nonce,
                cookie,
            })
    }

    pub(super) fn remember(
        &mut self,
        source: SocketAddr,
        client_nonce: u64,
        cookie: u64,
        cookie_epoch: u64,
        now_ms: u64,
    ) {
        let current = epoch(now_ms);
        for slot in &mut self.slots {
            if slot.epoch.saturating_add(1) < current {
                *slot = ReplayEpoch::default();
            }
        }
        // A cookie this old no longer validates, so nothing can replay it.
        if cookie_epoch.saturating_add(1) < current {
            return;
        }
        let slot = &mut self.slots[slot_index(cookie_epoch)];
        if slot.epoch != cookie_epoch {
            *slot = ReplayEpoch {
                epoch: cookie_epoch,
                confirms: BTreeSet::new(),
            };
        }
        slot.confirms.insert(VerifiedConfirm {
            source,
            client_nonce,
            cookie,
        });
    }

    #[cfg(test)]
    pub(super) fn occupied(&self) -> usize {
        self.slots.iter().map(|slot| slot.confirms.len()).sum()
    }
}

const fn slot_index(cookie_epoch: u64) -> usize {
    (cookie_epoch % 2) as usize
}

impl Default for ChallengeLimiter {
    fn default() -> Self {
        Self {
            buckets: [None; SOURCE_PREFIX_BUCKETS],
        }
    }
}

impl ChallengeLimiter {
    pub(super) fn allow(
        &mut self,
        source: SocketAddr,
        now_ms: u64,
        burst: u16,
        refill_ms: u64,
    ) -> bool {
        let prefix = SourcePrefix::from(source);
        let index = self
            .buckets
            .iter()
            .position(|bucket| bucket.is_some_and(|bucket| bucket.prefix == prefix))
            .or_else(|| self.buckets.iter().position(Option::is_none))
            .unwrap_or_else(|| {
                self.buckets
                    .iter()
                    .enumerate()
                    .min_by_key(|(index, bucket)| {
                        (
                            bucket
                                .expect("a full limiter has no empty bucket")
                                .last_seen_ms,
                            *index,
                        )
                    })
                    .map_or(0, |(index, _)| index)
            });
        let bucket = self.buckets[index].get_or_insert(PrefixBucket {
            prefix,
            tokens: burst,
            last_refill_ms: now_ms,
            last_seen_ms: now_ms,
        });
        if bucket.prefix != prefix {
            *bucket = PrefixBucket {
                prefix,
                tokens: burst,
                last_refill_ms: now_ms,
                last_seen_ms: now_ms,
            };
        }
        let elapsed = now_ms.saturating_sub(bucket.last_refill_ms);
        let refills = elapsed / refill_ms;
        match u16::try_from(u64::from(bucket.tokens).saturating_add(refills)) {
            // Below the burst, the part of an interval already waited
            // still counts toward the next token.
            Ok(tokens) if tokens < burst => {
                bucket.tokens = tokens;
                bucket.last_refill_ms += refills * refill_ms;
            }
            // A full bucket earns nothing, so its next interval starts now.
            _ => {
                bucket.tokens = burst;
                bucket.last_refill_ms = now_ms;
            }
        }
        bucket.last_seen_ms = now_ms;
        if bucket.tokens == 0 {
            return false;
        }
        bucket.tokens -= 1;
        true
    }

    #[cfg(test)]
    pub(super) fn occupied(&self) -> usize {
        self.buckets.iter().flatten().count()
    }
}

#[cfg(test)]
mod tests {
    use std::net::{Ipv4Addr, Ipv6Addr, SocketAddrV4, SocketAddrV6};
    use wasm_bindgen_test::wasm_bindgen_test;

    /// #254: tokens refill by whole intervals: none one millisecond short of
    /// an interval, one at exactly an interval, and never past the burst.
    #[wasm_bindgen_test(unsupported = test)]
    fn challenge_tokens_refill_by_whole_intervals() {
        let source: SocketAddr = "198.51.100.7:4000".parse().unwrap();
        let mut limiter = ChallengeLimiter::default();
        assert!(limiter.allow(source, 0, 2, 1_000));
        assert!(limiter.allow(source, 0, 2, 1_000));
        assert!(!limiter.allow(source, 999, 2, 1_000));
        assert!(
            limiter.allow(source, 1_000, 2, 1_000),
            "one interval refills one token"
        );
        assert!(!limiter.allow(source, 1_000, 2, 1_000));
        assert!(
            limiter.allow(source, 9_000, 2, 1_000),
            "refills cap at the burst"
        );
        assert!(limiter.allow(source, 9_000, 2, 1_000));
        assert!(!limiter.allow(source, 9_000, 2, 1_000));
    }

    use super::*;

    fn v4(a: u8, b: u8, c: u8, d: u8, port: u16) -> SocketAddr {
        SocketAddrV4::new(Ipv4Addr::new(a, b, c, d), port).into()
    }

    /// Defect (#993): a refill restarting the interval at the request that
    /// observed it, so the part of an interval already waited was lost and
    /// a prefix asking more often than the interval was refilled more
    /// slowly than configured. Oracle: the token bucket itself — a drained
    /// bucket's `k`th token is due `k` intervals after the drain, whenever
    /// it is asked for. With a 1,000 ms interval and requests every 700 ms,
    /// a request is admitted exactly when a due token is unspent: tokens
    /// due at 1,000 to 7,000 ms admit the requests at 1,400, 2,100, 3,500,
    /// 4,200, 5,600, 6,300 and 7,000 ms, seven in seven intervals.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_drained_bucket_earns_one_token_per_interval_however_often_it_is_asked() {
        let source = v4(198, 51, 100, 7, 4_000);
        let mut limiter = ChallengeLimiter::default();
        assert!(limiter.allow(source, 0, 2, 1_000));
        assert!(limiter.allow(source, 0, 2, 1_000));
        let admitted: Vec<u64> = (1..=10)
            .map(|request| request * 700)
            .filter(|&now_ms| limiter.allow(source, now_ms, 2, 1_000))
            .collect();
        assert_eq!(admitted, [1_400, 2_100, 3_500, 4_200, 5_600, 6_300, 7_000]);
    }

    /// Defect (#993): the same loss at the interval's edges. Oracle: tokens
    /// due 1,000, 2,000 and 3,000 ms after a bucket of two is drained at
    /// 0 — the first is spent one millisecond before the second is due,
    /// which is then there on time, and the third not a millisecond before
    /// 3,000.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_token_spent_late_does_not_delay_the_next() {
        let source = v4(198, 51, 100, 7, 4_000);
        let mut limiter = ChallengeLimiter::default();
        assert!(limiter.allow(source, 0, 2, 1_000));
        assert!(limiter.allow(source, 0, 2, 1_000));
        assert!(limiter.allow(source, 1_999, 2, 1_000));
        assert!(!limiter.allow(source, 1_999, 2, 1_000));
        assert!(limiter.allow(source, 2_000, 2, 1_000));
        assert!(!limiter.allow(source, 2_999, 2, 1_000));
        assert!(limiter.allow(source, 3_000, 2, 1_000));
    }

    /// Defect: a full bucket keeping the part of an interval it waited, so
    /// a prefix is answered `burst + 1` times at once. Oracle: `burst` is
    /// the most a prefix is answered in less than one interval — a bucket
    /// of two left alone for three and a half intervals answers two
    /// requests, and the third only a whole interval later.
    #[wasm_bindgen_test(unsupported = test)]
    fn a_full_bucket_keeps_no_part_of_an_interval() {
        let source = v4(198, 51, 100, 7, 4_000);
        let mut limiter = ChallengeLimiter::default();
        assert!(limiter.allow(source, 0, 2, 1_000));
        assert!(limiter.allow(source, 0, 2, 1_000));
        assert!(limiter.allow(source, 3_500, 2, 1_000));
        assert!(limiter.allow(source, 3_500, 2, 1_000));
        assert!(!limiter.allow(source, 3_500, 2, 1_000));
        assert!(!limiter.allow(source, 4_499, 2, 1_000));
        assert!(limiter.allow(source, 4_500, 2, 1_000));
    }

    /// Defect: any drift between the limiter and the bucket it implements,
    /// at any phase of the interval, burst or gap. Oracle: a brute-force
    /// model that keeps the bucket as milliseconds of credit (one request
    /// costs an interval, the bucket holds `burst` intervals), and the
    /// bucket's closed-form bound — any span of `t` ms admits at most
    /// `burst + t / interval` requests. Seeded schedules mix gaps of zero,
    /// under an interval, around its multiples and far past a full bucket.
    #[wasm_bindgen_test(unsupported = test)]
    fn the_limiter_matches_a_millisecond_credit_bucket() {
        let source = v4(198, 51, 100, 7, 4_000);
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut draw = |bound: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % bound
        };
        for (burst, interval) in [(1_u16, 1_u64), (1, 1_000), (4, 1_000), (3, 7), (64, 250)] {
            let mut limiter = ChallengeLimiter::default();
            let capacity = u64::from(burst) * interval;
            let (mut credit, mut now_ms) = (capacity, draw(5_000));
            let mut admitted = Vec::new();
            for request in 0..4_000 {
                let gap = match draw(8) {
                    0 | 1 => 0,
                    2 | 3 => draw(interval),
                    4 => interval * draw(4),
                    5 => interval * draw(4) + interval - 1,
                    6 => draw(3 * interval),
                    _ => draw(2 * capacity + interval),
                };
                now_ms += gap;
                credit = (credit + gap).min(capacity);
                let expected = credit >= interval;
                if expected {
                    credit -= interval;
                    admitted.push(now_ms);
                }
                assert_eq!(
                    limiter.allow(source, now_ms, burst, interval),
                    expected,
                    "burst {burst}, interval {interval}, request {request} at {now_ms}"
                );
            }
            // Requests admitted `burst` apart are at least an interval
            // apart, and so on for every multiple.
            for (first, &start) in admitted.iter().enumerate() {
                for (count, &end) in (2_u64..).zip(&admitted[first + 1..]) {
                    assert!(
                        count <= u64::from(burst) + (end - start) / interval,
                        "{count} admitted in {} ms; burst {burst}, interval {interval}",
                        end - start
                    );
                }
            }
            assert!(admitted.len() > 500, "the schedule barely ran");
        }
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn cookie_binds_full_address_nonce_and_current_or_previous_epoch() {
        let key = CookieKey::new([7; 32]);
        let source = v4(203, 0, 113, 9, 40_000);
        let cookie = key.issue(source, 11, COOKIE_EPOCH_MS - 1);

        assert_eq!(key.validate(source, 11, cookie, COOKIE_EPOCH_MS), Some(0));
        assert_eq!(key.validate(source, 11, cookie, COOKIE_EPOCH_MS * 2), None);
        assert_eq!(
            key.validate(v4(203, 0, 113, 9, 40_001), 11, cookie, 0),
            None
        );
        assert_eq!(
            key.validate(v4(203, 0, 113, 10, 40_000), 11, cookie, 0),
            None
        );
        assert_eq!(key.validate(source, 12, cookie, 0), None);

        let v6_source: SocketAddr = SocketAddrV6::new(Ipv6Addr::LOCALHOST, 40_000, 7, 3).into();
        let v6_cookie = key.issue(v6_source, 22, 0);
        let different_scope: SocketAddr =
            SocketAddrV6::new(Ipv6Addr::LOCALHOST, 40_000, 7, 4).into();
        let different_flow: SocketAddr =
            SocketAddrV6::new(Ipv6Addr::LOCALHOST, 40_000, 8, 3).into();
        assert_eq!(key.validate(v6_source, 22, v6_cookie, 0), Some(0));
        assert_eq!(key.validate(different_scope, 22, v6_cookie, 0), None);
        assert_eq!(key.validate(different_flow, 22, v6_cookie, 0), None);
    }

    #[wasm_bindgen_test(unsupported = test)]
    fn limiter_uses_v4_24_and_v6_64_prefixes_and_never_grows() {
        let mut limiter = ChallengeLimiter::default();
        for host in 0..u16::MAX {
            let third = u8::try_from(host >> 8).unwrap();
            let fourth = u8::try_from(host & 0xff).unwrap();
            let source = v4(10, third, fourth, 1, host);
            let _ = limiter.allow(source, 0, 1, 1_000);
        }
        assert_eq!(limiter.occupied(), SOURCE_PREFIX_BUCKETS);

        let mut v4_prefix = ChallengeLimiter::default();
        assert!(v4_prefix.allow(v4(192, 0, 2, 1, 1), 0, 1, 1_000));
        assert!(!v4_prefix.allow(v4(192, 0, 2, 254, 65_000), 0, 1, 1_000));
        assert!(v4_prefix.allow(v4(192, 0, 3, 1, 1), 0, 1, 1_000));

        let mut v6_prefix = ChallengeLimiter::default();
        let left: SocketAddr =
            SocketAddrV6::new(Ipv6Addr::new(0x2001, 0xdb8, 1, 2, 3, 4, 5, 6), 1, 0, 0).into();
        let same: SocketAddr =
            SocketAddrV6::new(Ipv6Addr::new(0x2001, 0xdb8, 1, 2, 9, 8, 7, 6), 2, 0, 0).into();
        let other: SocketAddr =
            SocketAddrV6::new(Ipv6Addr::new(0x2001, 0xdb8, 1, 3, 3, 4, 5, 6), 1, 0, 0).into();
        assert!(v6_prefix.allow(left, 0, 1, 1_000));
        assert!(!v6_prefix.allow(same, 0, 1, 1_000));
        assert!(v6_prefix.allow(other, 0, 1, 1_000));
    }

    /// IPv4 clients of a dual-stack socket arrive as IPv4-mapped IPv6
    /// addresses and are bucketed by their IPv4 /24, not one shared /64.
    #[wasm_bindgen_test(unsupported = test)]
    fn limiter_buckets_ipv4_mapped_sources_by_their_v4_24() {
        let mapped = |a, b, c, d| -> SocketAddr {
            SocketAddrV6::new(Ipv4Addr::new(a, b, c, d).to_ipv6_mapped(), 40_000, 0, 0).into()
        };
        assert_ne!(
            SourcePrefix::from(mapped(10, 0, 0, 1)),
            SourcePrefix::from(mapped(10, 0, 1, 1))
        );
        assert_eq!(
            SourcePrefix::from(mapped(10, 0, 0, 1)),
            SourcePrefix::from(v4(10, 0, 0, 1, 40_000))
        );
    }

    /// #440: every confirm stays while its cookie can validate (its epoch
    /// and the next), however many arrive, and remembering an expired
    /// cookie's confirm evicts none of them.
    #[wasm_bindgen_test(unsupported = test)]
    fn verified_confirm_replay_cache_keeps_confirms_while_their_cookie_validates() {
        let source = |index: u16| {
            v4(
                203,
                u8::try_from(index >> 8).unwrap(),
                u8::try_from(index & 0xff).unwrap(),
                1,
                40_000,
            )
        };
        let mut cache = ConfirmReplayCache::default();
        for index in 0..1_000_u16 {
            cache.remember(
                source(index),
                1,
                u64::from(index) + 2,
                10,
                COOKIE_EPOCH_MS * 10,
            );
        }
        cache.remember(source(1_000), 1, 9, 11, COOKIE_EPOCH_MS * 11);
        cache.remember(source(1_001), 1, 9, 2, COOKIE_EPOCH_MS * 11);
        assert!((0..1_000_u16).all(|index| cache.contains(
            source(index),
            1,
            u64::from(index) + 2,
            10
        )));
        assert!(cache.contains(source(1_000), 1, 9, 11));
        assert!(!cache.contains(source(1_001), 1, 9, 2));

        cache.remember(source(1_002), 1, 9, 12, COOKIE_EPOCH_MS * 12);
        assert_eq!(cache.occupied(), 2);
        assert!(cache.contains(source(1_000), 1, 9, 11));
    }
}
