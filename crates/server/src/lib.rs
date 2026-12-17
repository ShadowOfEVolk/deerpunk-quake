//! Quake server gamelib: validates the id1 content, starts the requested map,
//! and then runs the authoritative QuakeC simulation on the server frame,
//! exchanging inputs/state with the local client through the Bridge channel
//! (`sv_map` cvar for the world, `skill` cvar for difficulty).
//!
//! The server's job is to load `progs.dat` + BSP once, keep the game VM alive
//! across level changes (so spawn parms transfer), tick the simulation with the
//! real delta time once a player is connected and sending commands, and push
//! back an authoritative `Frame` over the Bridge. Any VM/QC error is logged and
//! the session continues; nothing unwinds across the C ABI.

use std::cell::{Cell, RefCell};

use deerpunk_engine_sdk::{install_engine, install_gamelib_logger, EngineApi};
use quake_common::game::{Cmd, Server};

mod qc;

thread_local! {
    static SERVER_API: Cell<Option<&'static EngineApi>> = const { Cell::new(None) };
    /// Loaded game VM; kept alive from map start until the next map or shutdown.
    static RUNTIME: RefCell<Option<qc::Runtime>> = const { RefCell::new(None) };
    /// Bridge server half + player/session state for the per-frame pump.
    static HOST: RefCell<Option<HostLink>> = const { RefCell::new(None) };
}

/// Bridge server channel plus the gating state that holds the simulation until
/// a player is connected and actually sending commands.
struct HostLink {
    server: Server,
    connected: bool,
    started: bool,
    last_cmd: Option<Cmd>,
}

fn id1_vfs() -> Result<quake_common::Vfs, String> {
    let path = std::env::var("QUAKE_ID1")
        .map_err(|_| "QUAKE_ID1 not set — no id1 directory to load".to_string())?;
    quake_common::Vfs::open(std::path::Path::new(&path))
}

/// Validate and load `progs.dat` once (into the game VM we keep alive across
/// levels), parse the BSP, hand the map to the simulation (`StartMap`), and
/// signal the client. `reset` clears the per-session gate for fresh maps.
fn begin_map(
    api: &EngineApi,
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
            let mut rt = qc::Runtime::load(&progs).map_err(|e| format!("progs.dat: {e:#}"))?;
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
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rt.start(map, name, skill)))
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
                host.started = false;
                host.last_cmd = None;
                // Drop any coalesced old-map frame so stale events never leak
                // into the new map.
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
    let _ = api.cvar.register("sv_map", "", 0);
    let _ = api.cvar.register("skill", "0", 0);
    SERVER_API.with(|c| c.set(Some(api)));
    // Open the Bridge server half: the local client polls `sv_map`, connects
    // in-process and exchanges commands through the native SDK net transport.
    match Server::open(api) {
        Ok(server) => {
            HOST.with(|h| {
                *h.borrow_mut() = Some(HostLink {
                    server,
                    connected: false,
                    started: false,
                    last_cmd: None,
                })
            });
        }
        Err(e) => log::error!("[quake-sv] bridge server open: {e}"),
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
pub extern "C" fn server_frame(delta_time: f32) {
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
    let dt = delta_time.max(0.0);
    // The whole pump lives inside `HOST.with` so the `RefMut` (and the `Cmd`/`Frame`
    // borrows it hands out) stay scoped to the closure, never crossing cell bounds.
    HOST.with(|h| {
        let mut hb = h.borrow_mut();
        let Some(host) = hb.as_mut() else {
            return;
        };
        // Non-blocking receive; a broken/errored link is logged and recovered,
        // never unwound across the C ABI.
        match host.server.receive() {
            Ok(Some(cmd)) => {
                host.last_cmd = Some(cmd);
                host.started = true;
            }
            Ok(None) => {}
            Err(e) => log::warn!("[quake-sv] bridge receive: {e}"),
        }
        // Hold the initial simulation until a player is connected and actually
        // sending commands; only then start advancing with real game time.
        if !(host.connected && host.started) {
            return;
        }
        let Some(cmd) = host.last_cmd.as_ref() else {
            return;
        };
        let frame = RUNTIME.with_borrow_mut(|slot| {
            let rt = slot.as_mut()?;
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rt.tick(cmd, dt))) {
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
        // Only a freshly produced frame is folded into the coalesced stream
        // (never re-send the previous tick's frame, which would re-accumulate
        // its one-shot events).
        if let Some(frame) = frame {
            if let Err(e) = host.server.send(frame) {
                log::warn!("[quake-sv] bridge send: {e}");
            }
        }
        // Retry any coalesced frame still waiting on a free blob slot; a
        // no-op when nothing is pending.
        host.server.flush();
    });
}

#[no_mangle]
pub extern "C" fn server_shutdown() {
    RUNTIME.with(|slot| *slot.borrow_mut() = None);
    HOST.with(|h| *h.borrow_mut() = None);
    if let Some(api) = SERVER_API.with(|c| c.get()) {
        api.net.set_server_enabled(false);
    }
    log::info!("[quake-sv] shutdown");
}

#[no_mangle]
pub extern "C" fn server_player_connected(slot: u32) {
    log::info!("[quake-sv] player {slot} connected");
    HOST.with_borrow_mut(|hb| {
        if let Some(host) = hb.as_mut() {
            host.connected = true;
        }
    });
}

#[no_mangle]
pub extern "C" fn server_player_disconnected(slot: u32) {
    log::info!("[quake-sv] player {slot} disconnected");
    HOST.with_borrow_mut(|hb| {
        if let Some(host) = hb.as_mut() {
            host.connected = false;
        }
    });
}

/// Join-init phases: a viewer needs no per-phase snapshot work.
#[no_mangle]
pub extern "C" fn server_join_init(_slot: u32, _phase: u32) {}
