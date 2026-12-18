//! Quake server gamelib: validates the id1 content, starts the requested map,
//! and then runs the authoritative QuakeC simulation on the server frame,
//! publishing replicated entities and sending player feedback via user messages.

use std::cell::{Cell, RefCell};

use deerpunk_engine_sdk::{install_engine, install_gamelib_logger, EngineApi};
use quake_common::game::Server;

mod inspection;
mod qc;

thread_local! {
    static SERVER_API: Cell<Option<&'static EngineApi>> = const { Cell::new(None) };
    /// Loaded game VM; kept alive from map start until the next map or shutdown.
    static RUNTIME: RefCell<Option<qc::Runtime>> = const { RefCell::new(None) };
    /// Native user commands and player messages for this session.
    static HOST: RefCell<Option<HostLink>> = const { RefCell::new(None) };
}

/// The local player connection and its current authoritative pawn.
struct HostLink {
    server: Server,
    connected: bool,
    /// Flecs entity currently bound via `set_player_entity` (slot 0), so the
    /// engine's post-tick usercmd ack carries a position. Rebound on change.
    bound: Option<u64>,
}

/// Publish the player edict's Flecs entity to the engine. Idempotent: only
/// re-binds when the player entity changed (connect, map change, respawn).
fn bind_player(api: &'static EngineApi) {
    let entity = RUNTIME.with_borrow(|r| r.as_ref().and_then(qc::Runtime::player_entity));
    HOST.with_borrow_mut(|hb| {
        let Some(host) = hb.as_mut() else {
            return;
        };
        if host.connected && host.bound != entity {
            api.net.set_player_entity(0, entity.unwrap_or(0));
            host.bound = entity;
        }
    });
}

fn id1_vfs() -> Result<quake_common::Vfs, String> {
    let path = std::env::var("QUAKE_ID1")
        .map_err(|_| "QUAKE_ID1 not set — no id1 directory to load".to_string())?;
    quake_common::Vfs::open(std::path::Path::new(&path))
}

/// Server-side PVS: zone = BSP leaf id - 1, solid leaf 0 excluded. Preload
/// one row per leaf that carries vis data; a player zone selection then is a
/// lookup, no copying. Missing rows leave the zone unrestricted.
fn preload_visibility(api: &'static EngineApi, map: &quake_common::bsp::Map) -> Result<(), String> {
    let zones = map.leafs.len().saturating_sub(1) as u32;
    api.visibility
        .configure(zones)
        .map_err(|e| format!("configure: {e}"))?;
    for (zone, leaf) in map.leafs.iter().enumerate().skip(1) {
        let zone = (zone - 1) as u32;
        if leaf.contents == quake_common::bsp::CONTENTS_SOLID {
            continue;
        }
        if let Some(row) = &leaf.vis_row {
            api.visibility
                .set_zone_pvs(zone, row)
                .map_err(|e| format!("zone {zone}: {e}"))?;
        }
    }
    Ok(())
}

/// Validate and load `progs.dat` once (into the game VM we keep alive across
/// levels), parse the BSP, hand the map to the simulation (`StartMap`), and
/// signal the client. `reset` clears the per-session gate for fresh maps.
fn begin_map(
    api: &'static EngineApi,
    vfs: &quake_common::Vfs,
    name: &str,
    skill: f32,
    reset: bool,
) -> Result<(), String> {
    let fresh = RUNTIME.with(|r| r.borrow().is_none());
    if fresh {
        let progs = vfs
            .read("progs.dat")
            .map_err(|e| format!("progs.dat: {e}"))?;
        // QC code may panic; catch it here so it never crosses the C ABI boundary.
        let (rt, parms) = std::panic::catch_unwind(|| -> Result<_, String> {
            let mut rt = qc::Runtime::with_api(&progs, Some(api))
                .map_err(|e| format!("progs.dat: {e:#}"))?;
            let parms = rt.new_parms().map_err(|e| format!("SetNewParms: {e:#}"))?;
            Ok((rt, parms))
        })
        .map_err(|_| "progs.dat: VM panicked".to_string())
        .and_then(|r| r)?;
        // Quake 1.06 spawn parms: parm2 = health, parm4 = ammo_shells.
        log::info!(
            "[quake-sv] progs.dat OK ({} bytes); spawn: health {} shells {}",
            progs.len(),
            parms[1],
            parms[3]
        );
        RUNTIME.with(|r| *r.borrow_mut() = Some(rt));
    }
    let bsp = vfs
        .read(&format!("maps/{name}.bsp"))
        .map_err(|e| format!("maps/{name}.bsp: {e}"))?;
    let palette = vfs
        .read("gfx/palette.lmp")
        .map_err(|e| format!("gfx/palette.lmp: {e}"))?;
    let map = quake_common::bsp::Map::parse(&bsp, &palette)?;
    preload_visibility(api, &map)?;
    log::info!(
        "[quake-sv] map '{name}' OK: {} surfaces, {} textures, spawn ({:.1} {:.1} {:.1}) yaw {:.0}",
        map.surfaces.len(),
        map.textures.len(),
        map.spawn[0],
        map.spawn[1],
        map.spawn[2],
        map.yaw
    );
    RUNTIME.with_borrow_mut(|slot| {
        let Some(rt) = slot.as_mut() else {
            return Err("runtime not initialized".to_string());
        };
        // `start` takes ownership of the parsed map (Simulation owns the VM copy).
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            rt.start(map, name, skill)?;
            rt.sync_mirrors(api)?;
            Ok::<_, anyhow::Error>(())
        }))
        .map_err(|_| format!("StartMap('{name}'): VM panicked").to_string())
        .and_then(|r| r.map_err(|e| format!("StartMap('{name}'): {e:#}")))
    })?;
    let _ = api.cvar.set("sv_map", name);
    api.net.set_server_enabled(true);
    // Activation makes the host connect the local client in-process.
    api.net.server_activated();
    if reset {
        HOST.with_borrow_mut(|hb| {
            if let Some(host) = hb.as_mut() {
                host.connected = false;
                host.bound = None;
                host.server.reset();
            }
        });
    }
    Ok(())
}

#[no_mangle]
pub extern "C" fn server_init(data: deerpunk_engine_sdk::ServerInitData) {
    let api = install_engine(data.ctx, data.resolver);
    let _ = install_gamelib_logger(api);
    inspection::register(api);
    let _ = api.cvar.register("sv_map", "", 0);
    let _ = api.cvar.register("skill", "0", 0);
    SERVER_API.with(|c| c.set(Some(api)));
    match Server::open(api) {
        Ok(server) => {
            HOST.with(|h| {
                *h.borrow_mut() = Some(HostLink {
                    server,
                    connected: false,
                    bound: None,
                })
            });
        }
        Err(e) => log::error!("[quake-sv] user message registration: {e}"),
    }
    log::info!("[quake-sv] init OK");
}

/// Engine ABI entry (`StartMap`): `world` is the bare map stem, `seed` unused
/// (viewer has no procedural content).
#[no_mangle]
pub extern "C" fn server_start_map(world_ptr: *const u8, world_len: usize, _seed: i64) {
    let Some(api) = SERVER_API.with(|c| c.get()) else {
        log::error!("[quake-sv] server_start_map: no engine api");
        return;
    };
    let world = if world_ptr.is_null() || world_len == 0 {
        String::new()
    } else {
        unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(world_ptr, world_len)).into_owned()
        }
    };
    let name = if world.is_empty() {
        match std::env::var("QUAKE_MAP") {
            Ok(m) if !m.is_empty() => m,
            _ => {
                log::error!("[quake-sv] no map given (+map) and QUAKE_MAP unset");
                return;
            }
        }
    } else {
        world
    };

    let vfs = match id1_vfs() {
        Ok(v) => v,
        Err(e) => {
            log::error!("[quake-sv] {e}");
            return;
        }
    };
    let skill = api.cvar.get_f32("skill").unwrap_or(0.0);
    if let Err(e) = begin_map(api, &vfs, &name, skill, true) {
        log::error!("[quake-sv] map '{name}' failed: {e}");
    }
}

#[no_mangle]
pub extern "C" fn server_frame(_delta_time: f32) {
    let Some(api) = SERVER_API.with(|c| c.get()) else {
        return;
    };
    while let Some((slot, line)) = api.net.pop_client_command() {
        let Some(name) = line.strip_prefix("changelevel ") else {
            continue;
        };
        if slot != 0
            || name.is_empty()
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            continue;
        }
        if let Err(e) = id1_vfs().and_then(|v| v.read(&format!("maps/{name}.bsp"))) {
            log::warn!("[quake-sv] changelevel: {e}");
            continue;
        }
        RUNTIME.with_borrow_mut(|r| {
            if let Some(rt) = r {
                rt.request_change(name.to_owned());
            }
        });
    }
    HOST.with(|h| {
        let mut hb = h.borrow_mut();
        let Some(host) = hb.as_mut() else {
            return;
        };
        // Hold the initial simulation until a player is connected and actually
        // sending commands; only then start advancing with real game time.
        if !host.connected {
            return;
        }
        // Drain the timed usercmd queue in order: one `tick` per command, for
        // exactly its duration. A broken/errored link is logged and the drain
        // stops — never unwound across the C ABI.
        let mut consumed = false;
        loop {
            let (cmd, dt) = match host.server.receive() {
                Ok(Some(pair)) => pair,
                Ok(None) => break,
                Err(e) => {
                    log::warn!("[quake-sv] UserCmd receive: {e}");
                    break;
                }
            };
            consumed = true;
            let frame = RUNTIME.with_borrow_mut(|slot| {
                let rt = slot.as_mut()?;
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rt.tick(&cmd, dt))) {
                    Ok(Ok(frame)) => Some(frame),
                    Ok(Err(e)) => {
                        log::error!("[quake-sv] tick: {e:#}");
                        None
                    }
                    Err(_) => {
                        log::error!("[quake-sv] tick: VM panicked");
                        None
                    }
                }
            });
            match frame {
                Some(state) => {
                    if let Err(e) = host.server.send(state) {
                        log::warn!("[quake-sv] player messages: {e}");
                    }
                }
                None => break,
            }
        }
        // Mirrors are change-keyed, so syncing once per drain only costs a
        // compare when nothing moved, and keeps the player entity's transform
        // fresh for the ack even while paused or invisible.
        if consumed {
            RUNTIME.with_borrow_mut(|slot| {
                let Some(rt) = slot.as_mut() else { return };
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    rt.sync_mirrors(api)
                })) {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => log::error!("[quake-sv] mirror sync: {e:#}"),
                    Err(_) => log::error!("[quake-sv] mirror sync panicked"),
                }
            });
            // Player PVS zone after movement; pushes only on eye-leaf change.
            RUNTIME.with_borrow_mut(|slot| {
                if let Some(rt) = slot.as_mut() {
                    rt.sync_player_zone(api);
                }
            });
        }
    });
    bind_player(api);
}

#[no_mangle]
pub extern "C" fn server_shutdown() {
    drop(RUNTIME.take());
    HOST.with(|h| *h.borrow_mut() = None);
    if let Some(api) = SERVER_API.with(|c| c.get()) {
        api.net.set_server_enabled(false);
    }
    log::info!("[quake-sv] shutdown");
}

#[no_mangle]
pub extern "C" fn server_player_connected(slot: u32) {
    log::info!("[quake-sv] player {slot} connected");
    // The host link is slot 0; other slots have no usercmd channel to rebind.
    if slot != 0 {
        return;
    }
    HOST.with_borrow_mut(|hb| {
        if let Some(host) = hb.as_mut() {
            host.connected = true;
            // A stale cached id must not swallow the rebind on a fresh join.
            host.bound = None;
        }
    });
    if let Some(api) = SERVER_API.with(|c| c.get()) {
        bind_player(api);
        // Push the player zone before the engine's first snapshot for the slot.
        RUNTIME.with_borrow_mut(|slot| {
            if let Some(rt) = slot.as_mut() {
                rt.sync_player_zone(api);
            }
        });
    }
}

#[no_mangle]
pub extern "C" fn server_player_disconnected(slot: u32) {
    log::info!("[quake-sv] player {slot} disconnected");
    if slot != 0 {
        return;
    }
    HOST.with_borrow_mut(|hb| {
        if let Some(host) = hb.as_mut() {
            host.connected = false;
            host.bound = None;
        }
    });
    if let Some(api) = SERVER_API.with(|c| c.get()) {
        api.net.set_player_entity(0, 0);
        // The engine drops the slot's PVS on disconnect; forget our cache so
        // a reconnect re-pushes.
        RUNTIME.with_borrow_mut(|slot| {
            if let Some(rt) = slot.as_mut() {
                rt.invalidate_player_zone();
            }
        });
    }
}

/// Join-init phases: a viewer needs no per-phase snapshot work.
#[no_mangle]
pub extern "C" fn server_join_init(_slot: u32, _phase: u32) {}
