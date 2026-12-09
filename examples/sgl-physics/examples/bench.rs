//! Short, deterministic pure-CPU virtual-time benchmark suite for
//! `sgl-physics`, `sgl-core`, and `sgl-net` (issue #1068).
//!
//! Runs two sub-second virtual-time cases (zero sleeps, `< 1 s` total):
//! - `sim-physics-world`: 600 fixed 60 Hz steps of 256 capsule/box characters
//!   (`move_and_slide` over a collider + voxel world), 64 vehicles
//!   (`sgl_physics::planar::advance`), and 512 `TriangleSet` sight/ground
//!   queries per step.
//! - `sim-net-virtual`: 1,000 virtual-time ticks of
//!   `sgl_net::udp::simulated::SimulatedNetwork` carrying per-tick unreliable
//!   input packets, latest-state `MoverState` snapshots (`postcard`), and
//!   reliable ordered events with `sgl_core::prediction::Predictor` replay.
//!
//! Run with:
//! `cargo run --release -p sgl-physics-examples --example bench [-- --case <substr>] [--steps N] [--ticks N] [--json]`

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

#[cfg(target_arch = "wasm32")]
fn main() {}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    bench::main()
}

#[cfg(not(target_arch = "wasm32"))]
mod bench {
    use std::error::Error;
    use std::net::SocketAddr;
    use std::time::Instant;

    use serde::{Deserialize, Serialize};
    use serde_json::{Value, json};
    use sgl_core::math::{Vec2, Vec3};
    use sgl_core::prediction::{InputQueue, Predictor, ReconcileError};
    use sgl_net::udp::simulated::{SimulatedConfig, SimulatedNetwork};
    use sgl_net::udp::{ClientEndpoint, EndpointConfig, ServerEndpoint};
    use sgl_net::{ClientEvent, ClientIo, ConnectionId, Delivery, Lane, ServerEvent, ServerIo};
    use sgl_physics::planar::{self, Body as PlanarBody, Settings as PlanarSettings};
    use sgl_physics::{
        ALL_LAYERS, CellWorld, Collider, ColliderSet, Cut, MoverConfig, MoverOptions,
        MoverSettings, MoverState, Shape, TriangleSet, ground_under, move_and_slide, ray,
    };

    const DEFAULT_PHYSICS_STEPS: usize = 600;
    const DEFAULT_NET_TICKS: usize = 1000;
    const DT: f32 = 1.0 / 60.0;

    struct Options {
        cases: Vec<String>,
        steps: usize,
        ticks: usize,
        json: bool,
    }

    impl Options {
        fn parse() -> Result<Self, Box<dyn Error>> {
            let mut opts = Self {
                cases: Vec::new(),
                steps: DEFAULT_PHYSICS_STEPS,
                ticks: DEFAULT_NET_TICKS,
                json: false,
            };
            let mut args = std::env::args().skip(1);
            while let Some(arg) = args.next() {
                match arg.as_str() {
                    "--case" => {
                        let pat = args.next().ok_or("--case requires a substring")?;
                        opts.cases.push(pat);
                    }
                    "--steps" => {
                        opts.steps = args.next().ok_or("--steps requires a count")?.parse()?;
                    }
                    "--ticks" => {
                        opts.ticks = args.next().ok_or("--ticks requires a count")?.parse()?;
                    }
                    "--frames" => {
                        let n: usize = args.next().ok_or("--frames requires a count")?.parse()?;
                        opts.steps = n;
                        opts.ticks = n;
                    }
                    "--json" => opts.json = true,
                    "--help" | "-h" => {
                        println!(
                            "sgl-physics bench [--case <substr>] [--steps N] [--ticks N] [--json]"
                        );
                        std::process::exit(0);
                    }
                    other => return Err(format!("unknown option: {other}").into()),
                }
            }
            if opts.steps == 0 || opts.ticks == 0 {
                return Err("--steps and --ticks must be at least 1".into());
            }
            Ok(opts)
        }

        fn matches(&self, name: &str) -> bool {
            self.cases.is_empty() || self.cases.iter().any(|c| name.contains(c.as_str()))
        }
    }

    fn round2(v: f64) -> f64 {
        (v * 100.0).round() / 100.0
    }

    fn round4(v: f64) -> f64 {
        (v * 10_000.0).round() / 10_000.0
    }

    fn median_and_p95(values: &mut [f64]) -> (f64, f64) {
        values.sort_by(f64::total_cmp);
        let at = |share: f64| {
            if values.is_empty() {
                0.0
            } else {
                let idx = ((values.len() - 1) as f64 * share).round() as usize;
                values[idx.min(values.len() - 1)]
            }
        };
        (at(0.5), at(0.95))
    }

    // -------------------------------------------------------------------------
    // Case 1: sim-physics-world

    struct PhysicsResult {
        steps: usize,
        wall_ms: f64,
        us_per_step_median: f64,
        us_per_step_p95: f64,
        contacts: u64,
        impacts: u64,
        query_hits: u64,
    }

    impl PhysicsResult {
        fn to_json(&self) -> Value {
            json!({
                "name": "sim-physics-world",
                "suite": "sim",
                "steps": self.steps,
                "wall_ms": round2(self.wall_ms),
                "us_per_step_median": round2(self.us_per_step_median),
                "us_per_step_p95": round2(self.us_per_step_p95),
                "cpu_median_ms": round4(self.us_per_step_median / 1000.0),
                "cpu_p95_ms": round4(self.us_per_step_p95 / 1000.0),
                "contacts": self.contacts,
                "impacts": self.impacts,
                "query_hits": self.query_hits,
            })
        }
    }

    fn build_terrain_triangles() -> Result<TriangleSet, Box<dyn Error>> {
        const GRID: usize = 20;
        const SPAN: f32 = 40.0;
        let stride = GRID + 1;
        let mut positions = Vec::with_capacity(stride * stride + 8);
        for j in 0..=GRID {
            for i in 0..=GRID {
                let x = -SPAN * 0.5 + (i as f32 / GRID as f32) * SPAN;
                let z = -SPAN * 0.5 + (j as f32 / GRID as f32) * SPAN;
                let y = 0.6 * (x * 0.25).sin() * (z * 0.25).cos() + 0.2 * (x * 0.1).cos();
                positions.push(Vec3::new(x, y, z));
            }
        }
        let mut indices = Vec::with_capacity(GRID * GRID * 6 + 12);
        for j in 0..GRID {
            for i in 0..GRID {
                let a = (j * stride + i) as u32;
                let b = a + 1;
                let c = a + stride as u32;
                let d = c + 1;
                indices.extend([a, c, b, b, c, d]);
            }
        }
        // Overhead bridge deck so ground_under & sight rays traverse multi-layer BVH nodes.
        let base = positions.len() as u32;
        positions.extend([
            Vec3::new(-12.0, 4.0, -3.0),
            Vec3::new(12.0, 4.0, -3.0),
            Vec3::new(12.0, 4.0, 3.0),
            Vec3::new(-12.0, 4.0, 3.0),
        ]);
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);

        let tri_set = TriangleSet::new(&positions, &indices, &[1])?;
        Ok(tri_set)
    }

    #[allow(clippy::too_many_lines)]
    fn run_physics_world(steps: usize) -> Result<PhysicsResult, Box<dyn Error>> {
        // Static collider set: arena floor, perimeter walls, steps, ramps, pillars.
        let mut colliders = ColliderSet::<Vec3>::new(4.0);
        colliders.insert(Collider::new(
            1,
            Shape::Box {
                half: Vec3::new(32.0, 0.5, 32.0),
            },
            Vec3::new(0.0, -0.5, 0.0),
        ));
        for (id, pos, half) in [
            (2, Vec3::new(-32.5, 3.0, 0.0), Vec3::new(0.5, 3.0, 32.0)),
            (3, Vec3::new(32.5, 3.0, 0.0), Vec3::new(0.5, 3.0, 32.0)),
            (4, Vec3::new(0.0, 3.0, -32.5), Vec3::new(32.0, 3.0, 0.5)),
            (5, Vec3::new(0.0, 3.0, 32.5), Vec3::new(32.0, 3.0, 0.5)),
        ] {
            colliders.insert(Collider::new(id, Shape::Box { half }, pos));
        }
        for i in 0..24u64 {
            let col = (i % 6) as f32 - 2.5;
            let row = (i / 6) as f32 - 1.5;
            let pos = Vec3::new(col * 9.0, 1.0, row * 12.0);
            let collider = if i.is_multiple_of(3) {
                Collider::new(
                    100 + i,
                    Shape::Box {
                        half: Vec3::new(2.0, 1.0, 2.0),
                    },
                    pos,
                )
                .with_cut(Cut::new(Vec3::new(-1.0, 2.0, 0.0), 0.0))
            } else {
                Collider::new(
                    100 + i,
                    Shape::Box {
                        half: Vec3::new(1.2, 1.5, 1.2),
                    },
                    pos + Vec3::new(0.0, 0.5, 0.0),
                )
            };
            colliders.insert(collider);
        }

        // Procedural voxel CellWorld paired with the ColliderSet.
        let voxels = CellWorld::<Vec3, _>::new(2.0, |cell, out| {
            let (cx, cy, cz) = (cell.x, cell.y, cell.z);
            if cy == 0 && (cx + cz).rem_euclid(7) == 0 && cx.abs() < 12 && cz.abs() < 12 {
                out.push(Collider::new(
                    500,
                    Shape::Box {
                        half: Vec3::new(0.5, 0.14, 0.5),
                    },
                    Vec3::new(0.5, 0.14, 0.5),
                ));
            }
        });
        let world = (&colliders, &voxels);

        let config = MoverConfig::new(MoverSettings {
            up: Vec3::Y,
            skin: 0.01,
            snap_distance: 0.1,
            normal_threshold: 0.7,
            block_epsilon: 1e-4,
        });
        let options = MoverOptions {
            step_height: 0.35,
            ..MoverOptions::default()
        };

        // 256 capsule/box characters.
        let capsule_shape = Shape::<Vec3>::Capsule {
            half_axis: Vec3::new(0.0, 0.55, 0.0),
            radius: 0.32,
        };
        let box_shape = Shape::<Vec3>::Box {
            half: Vec3::new(0.32, 0.85, 0.32),
        };
        let mut movers: Vec<MoverState<Vec3>> = (0..256)
            .map(|i| {
                let col = (i % 16) as f32 - 7.5;
                let row = (i / 16) as f32 - 7.5;
                MoverState {
                    position: Vec3::new(col * 3.4, 1.2, row * 3.4),
                    ..MoverState::default()
                }
            })
            .collect();

        // 64 planar vehicles on a ring track.
        let veh_half = Vec2::new(1.1, 0.65);
        let veh_inv_mass = 1.0 / 1200.0;
        let veh_inv_inertia = planar::box_inverse_inertia(1200.0, veh_half);
        let mut vehicles: Vec<PlanarBody> = (0..64)
            .map(|i| {
                let ring = (i / 16) as f32;
                let idx = (i % 16) as f32;
                let angle = idx * std::f32::consts::TAU / 16.0 + ring * 0.2;
                let radius = 14.0 + ring * 5.0;
                let pos = Vec2::new(angle.cos() * radius, angle.sin() * radius);
                let tangent = Vec2::new(-angle.sin(), angle.cos());
                PlanarBody {
                    id: (i + 1) as u64,
                    shape: Shape::Box { half: veh_half },
                    position: pos,
                    heading: tangent,
                    velocity: tangent * (6.0 + (i % 4) as f32 * 1.5),
                    spin: 0.15,
                    inverse_mass: veh_inv_mass,
                    inverse_inertia: veh_inv_inertia,
                }
            })
            .collect();
        let planar_settings = PlanarSettings::new(0.35, 0.4);

        // Multi-tiered TriangleSet for 512 sight + ground queries per step.
        let triangles = build_terrain_triangles()?;

        let mut step_us = Vec::with_capacity(steps);
        let mut total_contacts = 0u64;
        let mut total_impacts = 0u64;
        let mut total_hits = 0u64;

        let wall_start = Instant::now();
        for step in 0..steps {
            let t = step as f32 * DT;
            let step_start = Instant::now();

            // 1. 256 capsule/box characters via move_and_slide.
            for (idx, mover) in movers.iter_mut().enumerate() {
                let phase = t * 1.2 + idx as f32 * 0.37;
                mover.velocity.x = phase.cos() * 4.2;
                mover.velocity.z = phase.sin() * 4.2;
                if mover.floor.is_some() && (step + idx).is_multiple_of(90) {
                    mover.velocity.y = 6.5;
                } else {
                    mover.velocity.y -= 24.0 * DT;
                }
                let shape = if idx.is_multiple_of(2) {
                    &capsule_shape
                } else {
                    &box_shape
                };
                if let Ok(c) = move_and_slide(mover, shape, DT, &world, &config, &options) {
                    total_contacts += u64::from(c.floor) + u64::from(c.wall) + u64::from(c.ceiling);
                }
            }

            // 2. 64 vehicles via planar::advance (keep steering toward ring).
            for (idx, body) in vehicles.iter_mut().enumerate() {
                let radial = body.position.normalize_or_zero();
                let tangent = Vec2::new(-radial.y, radial.x);
                let target_r = 14.0 + (idx / 16) as f32 * 5.0;
                let pull = (target_r - body.position.length()) * 0.6;
                let weave = ((t * 1.8 + idx as f32 * 0.5).sin()) * 1.4;
                let desired = tangent * (7.5 + (idx % 4) as f32) + radial * (pull + weave);
                body.velocity = body.velocity.lerp(desired, 0.12);
                body.spin = (body.spin * 0.92).clamp(-1.5, 1.5);
            }
            let impacts = planar::advance(&mut vehicles, DT, &planar_settings, |_, _| true);
            total_impacts += impacts.len() as u64;

            // 3. 512 TriangleSet sight (ray) and ground_under queries.
            for q in 0..256usize {
                let angle = t * 0.7 + q as f32 * 0.19;
                let x = (q % 16) as f32 * 2.2 - 16.5;
                let z = (q / 16) as f32 * 2.2 - 16.5;
                let origin = Vec3::new(x, 2.5, z);
                let dir = Vec3::new(angle.cos(), -0.35, angle.sin()) * 18.0;
                if let Ok(Some(_)) = ray(origin, dir, &triangles, ALL_LAYERS) {
                    total_hits += 1;
                }
                let sample = Vec3::new(x + 0.5 * angle.sin(), 2.0, z + 0.5 * angle.cos());
                if let Ok(Some(_)) = ground_under(sample, 3.0, 5.0, &triangles, ALL_LAYERS) {
                    total_hits += 1;
                }
            }

            step_us.push(step_start.elapsed().as_secs_f64() * 1e6);
        }
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        let (us_per_step_median, us_per_step_p95) = median_and_p95(&mut step_us);

        Ok(PhysicsResult {
            steps,
            wall_ms,
            us_per_step_median,
            us_per_step_p95,
            contacts: total_contacts,
            impacts: total_impacts,
            query_hits: total_hits,
        })
    }

    // -------------------------------------------------------------------------
    // Case 2: sim-net-virtual

    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
    struct NetInput {
        x: i8,
        z: i8,
        jump: bool,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct InputPacket {
        first_tick: u64,
        inputs: Vec<NetInput>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct SnapshotPacket {
        tick: u64,
        state: MoverState<Vec3>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct ReliableEvent {
        seq: u32,
        tick: u64,
        kind: u8,
        value: i32,
    }

    struct NetSimWorld {
        world: ColliderSet<Vec3>,
        config: MoverConfig<Vec3>,
        options: MoverOptions,
        body: Shape<Vec3>,
    }

    impl NetSimWorld {
        fn new() -> Self {
            let mut world = ColliderSet::new(4.0);
            world.insert(Collider::new(
                1,
                Shape::Box {
                    half: Vec3::new(24.0, 0.5, 24.0),
                },
                Vec3::new(0.0, -0.5, 0.0),
            ));
            world.insert(
                Collider::new(
                    2,
                    Shape::Box {
                        half: Vec3::new(2.5, 1.0, 6.0),
                    },
                    Vec3::new(6.0, 1.0, 0.0),
                )
                .with_cut(Cut::new(Vec3::new(-1.0, 2.0, 0.0), 0.0)),
            );
            Self {
                world,
                config: MoverConfig::new(MoverSettings {
                    up: Vec3::Y,
                    skin: 0.01,
                    snap_distance: 0.1,
                    normal_threshold: 0.7,
                    block_epsilon: 1e-4,
                }),
                options: MoverOptions {
                    step_height: 0.35,
                    ..MoverOptions::default()
                },
                body: Shape::Box {
                    half: Vec3::new(0.3, 0.9, 0.3),
                },
            }
        }

        #[allow(clippy::trivially_copy_pass_by_ref)]
        fn step(&self, state: &mut MoverState<Vec3>, _tick: u64, input: &NetInput) {
            state.velocity.x = f32::from(input.x) / 127.0 * 5.0;
            state.velocity.z = f32::from(input.z) / 127.0 * 5.0;
            if input.jump && state.floor.is_some() {
                state.velocity.y = 8.5;
            }
            state.velocity.y -= 25.0 * DT;
            let _ = move_and_slide(
                state,
                &self.body,
                DT,
                &self.world,
                &self.config,
                &self.options,
            );
        }
    }

    struct NetResult {
        ticks: usize,
        wall_ms: f64,
        us_per_tick_median: f64,
        us_per_tick_p95: f64,
        bytes_delivered: u64,
        messages_delivered: u64,
        replayed_inputs: u64,
        reliable_events: u64,
    }

    impl NetResult {
        fn to_json(&self) -> Value {
            json!({
                "name": "sim-net-virtual",
                "suite": "sim",
                "ticks": self.ticks,
                "wall_ms": round2(self.wall_ms),
                "us_per_tick_median": round2(self.us_per_tick_median),
                "us_per_tick_p95": round2(self.us_per_tick_p95),
                "cpu_median_ms": round4(self.us_per_tick_median / 1000.0),
                "cpu_p95_ms": round4(self.us_per_tick_p95 / 1000.0),
                "bytes_delivered": self.bytes_delivered,
                "messages_delivered": self.messages_delivered,
                "replayed_inputs": self.replayed_inputs,
                "reliable_events": self.reliable_events,
            })
        }
    }

    #[allow(clippy::too_many_lines)]
    fn run_net_virtual(ticks: usize) -> Result<NetResult, Box<dyn Error>> {
        let net_cfg = SimulatedConfig {
            one_way_latency_ms: 35,
            jitter_ms: 8,
            loss_per_10k: 200,
            duplicate_per_10k: 100,
            reorder_per_10k: 200,
            reorder_extra_ms: 15,
            ..SimulatedConfig::default()
        };
        let network = SimulatedNetwork::new(net_cfg, 0x0561_1068)?;
        let server_addr = SocketAddr::from(([10, 0, 0, 1], 4000));
        let mut server = ServerEndpoint::new(
            network.transport(server_addr),
            EndpointConfig::default(),
            [9; 32],
        )?;

        let client_count = 4usize;
        let mut clients: Vec<ClientEndpoint<_>> = (0..client_count)
            .map(|i| {
                let local = network.transport(SocketAddr::from(([10, 0, 1, (i + 1) as u8], 5000)));
                ClientEndpoint::connect(
                    local,
                    server_addr,
                    EndpointConfig::default(),
                    0,
                    (i + 1) as u64,
                )
            })
            .collect::<Result<_, _>>()?;

        let sim = NetSimWorld::new();
        let spawn = |idx: usize| MoverState {
            position: Vec3::new(-4.0 + idx as f32 * 2.0, 0.91, 0.0),
            ..MoverState::default()
        };

        let mut server_players: Vec<(ConnectionId, MoverState<Vec3>, InputQueue<NetInput>)> =
            Vec::new();
        let mut predictors: Vec<Option<Predictor<NetInput, MoverState<Vec3>>>> =
            (0..client_count).map(|_| None).collect();

        let mut now_ms = 0u64;
        // Let the handshake finish in virtual time (zero sleeps).
        for _ in 0..40 {
            now_ms += 16;
            for ev in server.poll(now_ms) {
                if let ServerEvent::Connected { conn } = ev {
                    let idx = server_players.len();
                    server_players.push((conn, spawn(idx), InputQueue::new(0, 64)));
                }
            }
            server.flush(now_ms);
            for client in &mut clients {
                let _ = client.poll(now_ms);
                client.flush(now_ms);
            }
            if server_players.len() == client_count {
                break;
            }
        }

        let mut tick_us = Vec::with_capacity(ticks);
        let mut bytes_delivered = 0u64;
        let mut messages_delivered = 0u64;
        let mut replayed_inputs = 0u64;
        let mut reliable_events = 0u64;
        let mut event_seq = 0u32;

        let wall_start = Instant::now();
        for tick in 0..ticks as u64 {
            now_ms += 16;
            let tick_start = Instant::now();

            // 1. Server polls incoming inputs & reliable events, steps players, sends LatestState + Reliable.
            for ev in server.poll(now_ms) {
                if let ServerEvent::Message {
                    conn,
                    delivery,
                    payload,
                } = ev
                {
                    bytes_delivered += payload.len() as u64;
                    messages_delivered += 1;
                    if delivery == Delivery::Unreliable(Lane::DEFAULT)
                        && let Ok(packet) = postcard::from_bytes::<InputPacket>(&payload)
                        && let Some((_, _, queue)) =
                            server_players.iter_mut().find(|(c, _, _)| *c == conn)
                    {
                        for (offset, inp) in packet.inputs.into_iter().enumerate() {
                            let _ = queue.push(packet.first_tick + offset as u64, inp);
                        }
                    } else if delivery == Delivery::RELIABLE_ORDERED {
                        reliable_events += 1;
                    }
                }
            }

            for (conn, state, queue) in &mut server_players {
                let (_, given) = queue.take();
                let inp = given.input().copied().unwrap_or_default();
                sim.step(state, tick, &inp);
                let snap = SnapshotPacket {
                    tick,
                    state: *state,
                };
                let bytes = postcard::to_allocvec(&snap)?;
                let _ = server.send(*conn, Delivery::LatestState, &bytes);

                // Every 8 ticks emit a reliable ordered gameplay event.
                if tick.is_multiple_of(8) {
                    event_seq = event_seq.wrapping_add(1);
                    let evt = ReliableEvent {
                        seq: event_seq,
                        tick,
                        kind: (event_seq % 4) as u8,
                        value: tick as i32,
                    };
                    let evt_bytes = postcard::to_allocvec(&evt)?;
                    let _ = server.send(*conn, Delivery::RELIABLE_ORDERED, &evt_bytes);
                }
            }
            server.flush(now_ms);

            // 2. Clients poll snapshots & reliable events, reconcile Predictor, predict & send inputs.
            for (idx, client) in clients.iter_mut().enumerate() {
                for ev in client.poll(now_ms) {
                    if let ClientEvent::Message { delivery, payload } = ev {
                        bytes_delivered += payload.len() as u64;
                        messages_delivered += 1;
                        if delivery == Delivery::LatestState
                            && let Ok(snap) = postcard::from_bytes::<SnapshotPacket>(&payload)
                        {
                            if let Some(pred) = &mut predictors[idx] {
                                match pred.reconcile(snap.tick, snap.state, |s, t, inp| {
                                    sim.step(s, t, inp);
                                }) {
                                    Ok(rec) => replayed_inputs += rec.replayed as u64,
                                    Err((ReconcileError::Ahead { .. }, state)) => {
                                        let mut fresh = Predictor::new(state, snap.tick + 1, 64);
                                        for _ in 0..8 {
                                            let _ =
                                                fresh.predict(NetInput::default(), |s, t, inp| {
                                                    sim.step(s, t, inp);
                                                });
                                        }
                                        predictors[idx] = Some(fresh);
                                    }
                                    Err((ReconcileError::Behind { .. }, _)) => {}
                                }
                            } else {
                                let mut fresh = Predictor::new(snap.state, snap.tick + 1, 64);
                                for _ in 0..8 {
                                    let _ = fresh.predict(NetInput::default(), |s, t, inp| {
                                        sim.step(s, t, inp);
                                    });
                                }
                                predictors[idx] = Some(fresh);
                            }
                        } else if delivery == Delivery::RELIABLE_ORDERED {
                            reliable_events += 1;
                        }
                    }
                }

                let inp = NetInput {
                    x: if (tick / 40).is_multiple_of(2) {
                        100
                    } else {
                        -100
                    },
                    z: if (tick / 30 + idx as u64).is_multiple_of(2) {
                        60
                    } else {
                        -60
                    },
                    jump: (tick + idx as u64 * 7).is_multiple_of(45),
                };
                if let Some(pred) = &mut predictors[idx] {
                    let _ = pred.predict(inp, |s, t, i| sim.step(s, t, i));
                    let all_pending: Vec<(u64, NetInput)> =
                        pred.pending().map(|(t, i)| (t, *i)).collect();
                    let tail_start = all_pending.len().saturating_sub(6);
                    if let Some(&(first_tick, _)) = all_pending.get(tail_start) {
                        let pkt = InputPacket {
                            first_tick,
                            inputs: all_pending[tail_start..].iter().map(|&(_, i)| i).collect(),
                        };
                        let bytes = postcard::to_allocvec(&pkt)?;
                        let _ = client.send(Delivery::Unreliable(Lane::DEFAULT), &bytes);
                    }
                }
                if tick.is_multiple_of(16) {
                    event_seq = event_seq.wrapping_add(1);
                    let evt = ReliableEvent {
                        seq: event_seq,
                        tick,
                        kind: 7,
                        value: i32::try_from(idx).unwrap_or(0),
                    };
                    let bytes = postcard::to_allocvec(&evt)?;
                    let _ = client.send(Delivery::RELIABLE_ORDERED, &bytes);
                }
                client.flush(now_ms);
            }

            tick_us.push(tick_start.elapsed().as_secs_f64() * 1e6);
        }
        let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
        let (us_per_tick_median, us_per_tick_p95) = median_and_p95(&mut tick_us);

        Ok(NetResult {
            ticks,
            wall_ms,
            us_per_tick_median,
            us_per_tick_p95,
            bytes_delivered,
            messages_delivered,
            replayed_inputs,
            reliable_events,
        })
    }

    pub fn main() -> Result<(), Box<dyn Error>> {
        let opts = Options::parse()?;
        let suite_start = Instant::now();

        let mut cases = Vec::new();
        let physics = if opts.matches("sim-physics-world") {
            let res = run_physics_world(opts.steps)?;
            cases.push(res.to_json());
            Some(res)
        } else {
            None
        };
        let net = if opts.matches("sim-net-virtual") {
            let res = run_net_virtual(opts.ticks)?;
            cases.push(res.to_json());
            Some(res)
        } else {
            None
        };

        let wall_ms = suite_start.elapsed().as_secs_f64() * 1000.0;
        if opts.json {
            let payload = json!({
                "suite": "sim",
                "wall_ms": round2(wall_ms),
                "cases": cases,
            });
            println!("{}", serde_json::to_string_pretty(&payload)?);
        } else {
            println!("sgl-physics + sgl-net virtual-time sim bench");
            println!(
                "{:<22} {:>12} {:>12} {:>10} {:>14}",
                "case", "med_us", "p95_us", "wall_ms", "details"
            );
            if let Some(p) = &physics {
                println!(
                    "{:<22} {:>10.1}us {:>10.1}us {:>8.1}ms contacts={} impacts={} hits={}",
                    "sim-physics-world",
                    p.us_per_step_median,
                    p.us_per_step_p95,
                    p.wall_ms,
                    p.contacts,
                    p.impacts,
                    p.query_hits
                );
            }
            if let Some(n) = &net {
                println!(
                    "{:<22} {:>10.1}us {:>10.1}us {:>8.1}ms msgs={} bytes={} replays={}",
                    "sim-net-virtual",
                    n.us_per_tick_median,
                    n.us_per_tick_p95,
                    n.wall_ms,
                    n.messages_delivered,
                    n.bytes_delivered,
                    n.replayed_inputs
                );
            }
            println!("Total sim wall time: {:.2}s", wall_ms / 1000.0);
        }

        Ok(())
    }
}
