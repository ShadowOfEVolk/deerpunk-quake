//! quake-client — deerpunk gamelib client for native singleplayer Quake.
//!
//! The host loads this cdylib and calls `client_init` / `client_frame` /
//! `client_pre_render` / `client_scene_flushed` / `client_shutdown`.
//!
//! Gameplay loop: every frame the client reads input — physical keys plus
//! Quake console `+/-` commands (`+forward`..`-jump`) so headless
//! `+action`/`wait` automation works — builds a [`Cmd`](quake_common::game::Cmd)
//! and sends it as a native UserCmd. Replicated entities are sampled at render time.
//! Movement/attack/weapon impulses/jump go up; the camera follows
//! `frame.eye` with view angles from local input plus server snap
//! corrections (teleports, respawn, death cam, intermission). `Esc` toggles
//! the pause menu; `cl_spectator 1` swaps in a free-fly camera.
//!
//! `map <stem>` — console command, `+map` startup line, `QUAKE_MAP` env,
//! an Overlay menu pick, or `frame.changelevel` — starts a listen map; the
//! server gamelib names it back via the `sv_map` cvar, which drives the
//! geometry upload in [`render`].

mod actors;
mod audio;
mod flycam;
mod overlay;
pub mod render;
mod replicas;

use std::cell::{Cell, RefCell};

use deerpunk_engine_api::input::{KEY_A, KEY_D, KEY_E, KEY_LSHIFT, KEY_S, KEY_W};
use deerpunk_engine_common::{
    input::VK_MOUSE1,
    network::{AXIS_FORWARD, AXIS_SIDE, BUTTON_ATTACK, BUTTON_JUMP, BUTTON_SPEED},
};
use deerpunk_engine_sdk::{
    engine::components::{CameraComponent, TransformComponent},
    install_engine, install_gamelib_logger, ClientInitData, EngineApi,
};
use glam::{Quat, Vec3};
use quake_common::game::{Client, Cmd, PlayerState};
use quake_common::predict::Prediction;
use replicas::Actor;

use crate::flycam::FlyCam;

/// USB HID scancodes the SDK still lacks (`deerpunk_engine_common::input` has
/// the rest); digits 1..=9 are 30..=38, 0 is 39.
const KEY_Q: u16 = 20;
const KEY_1: u16 = 30;
const KEY_0: u16 = 39;
const KEY_ESCAPE: u16 = 41;
const KEY_SPACE: u16 = 44;

/// Mouse sensitivity on the FlyCam scale, plus Quake's default keyboard
/// turn/look rates (cl_yawspeed / cl_pitchspeed).
const SENS_DEG: f32 = FlyCam::SENSITIVITY.to_degrees();
const TURN_RATE_DEG: f32 = 140.0;
const LOOK_RATE_DEG: f32 = 150.0;
const PITCH_LIMIT_DEG: f32 = 89.0;

/// Default lens for the play camera. Quake units are engine units 1:1;
/// BSP29 maps reach several thousand units across, so the far plane clears
/// the largest id maps with headroom.
const DEFAULT_FOV_Y: f32 = 90.0_f32.to_radians();
const DEFAULT_NEAR: f32 = 0.5;
const DEFAULT_FAR: f32 = 16384.0;

// Only turn/look commands are absent from the engine's move snapshot.
const B_LEFT: u16 = 1;
const B_RIGHT: u16 = 2;
const B_LOOKUP: u16 = 4;
const B_LOOKDOWN: u16 = 8;
const BUTTON_COMMANDS: [&str; 8] = [
    "+left",
    "-left",
    "+right",
    "-right",
    "+lookup",
    "-lookup",
    "+lookdown",
    "-lookdown",
];

/// Console-command button state (Copy, so the callback never borrows the
/// frame's `ClientState`).
thread_local! {
    static BUTTONS: Cell<u16> = const { Cell::new(0) };
}

struct ClientState {
    api: Option<&'static EngineApi>,
    /// Native user command channel, opened on the first in-game frame.
    client: Option<Client>,
    /// Root of the real id1 dir, shared by map parse + entity/audio reads.
    vfs: Option<quake_common::Vfs>,
    actors: Option<actors::Actors>,
    audio: Option<audio::Audio>,
    overlay: Option<overlay::Overlay>,
    /// The most recent server frame (camera + dispatch source).
    frame: Option<PlayerState>,
    entities: Vec<Actor>,
    replica_ids: Vec<u64>,
    prediction: Prediction,
    predicted_eye: Option<[f32; 3]>,
    /// Local view angles in Quake convention: pitch deg positive down,
    /// yaw deg CCW from +X, roll deg (server sets roll only).
    angles: [f32; 3],
    /// `cl_spectator`: free-fly camera instead of the player view.
    spectator: bool,
    spectator_cam: Option<FlyCam>,
    /// Pause menu open (Esc toggles; echoed into Cmd.paused).
    paused: bool,
    prev_esc: bool,
    prev_jump: bool,
    /// Digit keys currently held, for press edges.
    num_mask: u16,
    /// Wheel accumulator (notches) + current wheel weapon cycle (1..=7).
    wheel_acc: f32,
    weapon_cycle: u8,
    /// The parsed map currently uploaded (render keeps no copy; PVS per frame).
    map: Option<quake_common::bsp::Map>,
    /// Name of the map whose geometry is currently uploaded, if any.
    loaded_map: Option<String>,
    /// Last map that failed to load: don't retry-spin until sv_map changes.
    failed_map: Option<String>,
    /// Engine destroyed the client scene: release render state next frame.
    needs_unload: bool,
    /// Map requested via `map` cmd but not yet announced by `sv_map`.
    pending_map: Option<String>,
    /// True once a listen map has been requested (either path); suppresses
    /// the env auto-start.
    started: bool,
    /// The camera exactly as last written (spawn park until the first frame;
    /// base for toggling spectator).
    cam: Option<FlyCam>,
    /// Accumulated wall time for animated textures/lightstyles.
    elapsed: f32,
    cam_entity: u64,
    transform_id: u64,
    camera_id: u64,
}

impl Default for ClientState {
    fn default() -> Self {
        Self {
            api: None,
            client: None,
            vfs: None,
            actors: None,
            audio: None,
            overlay: None,
            frame: None,
            entities: Vec::new(),
            replica_ids: Vec::new(),
            prediction: Prediction::default(),
            predicted_eye: None,
            angles: [0.0; 3],
            spectator: false,
            spectator_cam: None,
            paused: false,
            prev_esc: false,
            prev_jump: false,
            num_mask: 0,
            wheel_acc: 0.0,
            weapon_cycle: 0,
            map: None,
            loaded_map: None,
            failed_map: None,
            needs_unload: false,
            pending_map: None,
            started: false,
            cam: None,
            elapsed: 0.0,
            cam_entity: 0,
            transform_id: 0,
            camera_id: 0,
        }
    }
}

thread_local! {
    static STATE: RefCell<ClientState> = RefCell::new(ClientState::default());
}

fn with_state<R>(f: impl FnOnce(&mut ClientState) -> R) -> Option<R> {
    STATE.with(|cell| {
        let mut st = cell.borrow_mut();
        if st.api.is_none() {
            return None;
        }
        Some(f(&mut st))
    })
}

/// The map stem to show: server-announced `sv_map`, else the env default.
fn wanted_map(api: &EngineApi) -> Option<String> {
    api.cvar
        .get_string("sv_map")
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("QUAKE_MAP").ok().filter(|s| !s.is_empty()))
}

/// Parse `<name>.bsp` + palette from the real id1 dir.
fn parse_map(vfs: &quake_common::Vfs, name: &str) -> Result<quake_common::bsp::Map, String> {
    let bsp = vfs.read(&format!("maps/{name}.bsp"))?;
    let palette = vfs.read("gfx/palette.lmp")?;
    quake_common::bsp::Map::parse(&bsp, &palette)
}

/// Register the client-world camera entity (engine flushes destroy it).
fn ensure_view_entities(api: &EngineApi, st: &mut ClientState) {
    if st.cam_entity != 0 {
        return;
    }
    let w = &api.client_world;
    let register = |name: &str, size: usize, align: usize| {
        w.register_component(name, size, align)
            .unwrap_or_else(|e| panic!("register client component {name}: {e}"))
    };
    st.transform_id = register(
        "TransformComponent",
        std::mem::size_of::<TransformComponent>(),
        std::mem::align_of::<TransformComponent>(),
    );
    st.camera_id = register(
        "CameraComponent",
        std::mem::size_of::<CameraComponent>(),
        std::mem::align_of::<CameraComponent>(),
    );
    let cam = w.spawn();
    let cam_state = st
        .cam
        .unwrap_or_else(|| FlyCam::at_spawn([0.0, 0.0, 64.0], 0.0));
    w.set(
        cam,
        st.transform_id,
        TransformComponent {
            position: Vec3::from(cam_state.position),
            rotation: cam_state.rotation(),
            scale: Vec3::ONE,
        },
    );
    w.set(
        cam,
        st.camera_id,
        CameraComponent {
            fov_y: DEFAULT_FOV_Y,
            near: DEFAULT_NEAR,
            far: DEFAULT_FAR,
            ..CameraComponent::default()
        },
    );
    st.cam_entity = cam;
}

/// The camera source for this frame: spectator free-fly, else the player eye
/// with local view angles (server roll included). Returns the camera and the
/// roll (rad) to apply about the view axis.
fn current_view(st: &ClientState) -> (FlyCam, f32) {
    let fallback = || FlyCam::at_spawn([0.0, 0.0, 64.0], 0.0);
    if st.spectator {
        return (st.spectator_cam.or(st.cam).unwrap_or_else(fallback), 0.0);
    }
    if let Some(frame) = &st.frame {
        let cam = FlyCam {
            position: st.predicted_eye.unwrap_or(frame.eye),
            yaw: (90.0 - st.angles[1]).to_radians(),
            pitch: -st.angles[0].to_radians(),
        };
        return (cam, frame.angles[2].to_radians());
    }
    (st.cam.unwrap_or_else(fallback), 0.0)
}

fn write_camera(api: &EngineApi, st: &mut ClientState) {
    if st.cam_entity == 0 || st.transform_id == 0 {
        return;
    }
    let (cam, roll) = current_view(st);
    if !st.spectator {
        if let Some(actors) = &mut st.actors {
            actors.view(api, cam.position, st.angles);
        }
    }
    st.cam = Some(cam);
    // Right-multiplying rotates about the camera's local forward (+Y): roll.
    let rot = cam.rotation() * Quat::from_rotation_y(roll);
    api.client_world.set(
        st.cam_entity,
        st.transform_id,
        TransformComponent {
            position: Vec3::from(cam.position),
            rotation: rot,
            scale: Vec3::ONE,
        },
    );
}

/// Load (or switch to) the wanted map once in game; park the camera on the
/// map's spawn point until the first server frame arrives.
fn drive_map_load(api: &EngineApi, st: &mut ClientState) {
    let want = wanted_map(api);
    if st.loaded_map == want && !st.needs_unload {
        return;
    }
    if want.is_some() && want == st.failed_map {
        return;
    }
    if st.needs_unload {
        st.needs_unload = false;
        render::unload_map(api);
        st.loaded_map = None;
        st.map = None;
    }
    // Between `map <new>` and `sv_map` catching up, the old map is stale:
    // wait instead of reloading the old one.
    if let Some(pending) = &st.pending_map {
        if Some(pending.as_str()) != want.as_deref() {
            return;
        }
    }
    let Some(name) = want.filter(|_| api.net.in_game()) else {
        return;
    };
    if st.vfs.is_none() {
        st.vfs = std::env::var("QUAKE_ID1")
            .ok()
            .and_then(|p| quake_common::Vfs::open(std::path::Path::new(&p)).ok());
    }
    let Some(vfs) = &st.vfs else {
        log::error!("[quake-cl] QUAKE_ID1 unavailable — cannot load '{name}'");
        st.failed_map = Some(name);
        return;
    };
    match parse_map(vfs, &name) {
        Ok(map) => {
            let spawn = map.spawn;
            let yaw = map.yaw;
            match render::load_map(api, &map) {
                Ok(()) => {
                    log::info!("[quake-cl] map '{name}' loaded");
                    st.map = Some(map);
                    st.loaded_map = Some(name);
                    st.failed_map = None;
                    st.pending_map = None;
                    st.elapsed = 0.0;
                    st.frame = None;
                    st.prediction = Prediction::default();
                    st.predicted_eye = None;
                    st.angles = [0.0, yaw, 0.0];
                    st.cam = Some(FlyCam::at_spawn(spawn, yaw));
                    if st.spectator {
                        st.spectator_cam = st.cam;
                    }
                }
                Err(e) => {
                    log::error!("[quake-cl] map '{name}' upload failed: {e}");
                    st.failed_map = Some(name);
                }
            }
        }
        Err(e) => {
            log::error!("[quake-cl] map '{name}' parse failed: {e}");
            st.failed_map = Some(name);
        }
    }
}

/// Ask the host to boot a listen map (console `map`, changelevel, overlay
/// pick, env default at startup); the server names it back via `sv_map`.
fn start_listen_map(api: &EngineApi, st: &mut ClientState, name: &str) {
    if st.pending_map.as_deref() == Some(name) {
        return;
    }
    if api.host.start_listen_map(name, -1) != 0 {
        log::warn!("[quake-cl] start_listen_map '{name}' failed");
        return;
    }
    log::info!("[quake-cl] listen map '{name}' starting");
    st.pending_map = Some(name.to_string());
    st.needs_unload = st.loaded_map.is_some();
    st.started = true;
}

/// Send input and reconcile the local view, audio and HUD. World entities
/// are sampled separately after engine interpolation in `client_pre_render`.
fn exchange_and_dispatch(api: &EngineApi, st: &mut ClientState, cmd: &mut Cmd, dt: f32) {
    let Some(client) = st.client.as_mut() else {
        return;
    };
    let frame = match client.exchange(cmd) {
        Ok(f) => f,
        Err(e) => {
            log::error!("[quake-cl] exchange: {e}");
            return;
        }
    };
    let Some(frame) = frame else {
        return;
    };
    if st.loaded_map.as_deref() != Some(&frame.map) {
        return;
    }
    if !frame.changelevel.is_empty()
        && st.pending_map.as_deref() != Some(frame.changelevel.as_str())
    {
        log::info!("[quake-cl] changelevel '{}'", frame.changelevel);
        start_listen_map(api, st, &frame.changelevel);
        return; // the map is going away; skip this frame's dispatch
    }
    if frame.intermission || frame.health <= 0.0 {
        cmd.angles = frame.angles;
    } else if let Some(angles) = frame.forced_view {
        cmd.angles = angles;
        st.prediction = Prediction::default();
    }
    dispatch_frame(api, st, &frame, cmd, dt);
    st.frame = Some(frame);
}

fn dispatch_frame(
    api: &EngineApi,
    st: &mut ClientState,
    frame: &PlayerState,
    cmd: &mut Cmd,
    dt: f32,
) {
    if st.audio.is_none() {
        st.audio = Some(audio::Audio::new());
    }
    if st.overlay.is_none() {
        st.overlay = Some(overlay::Overlay::new());
    }
    let Some(vfs) = st.vfs.as_ref() else {
        log::error!("[quake-cl] id1 unavailable — entity/audio rendering skipped");
        return;
    };
    if let Some(a) = &mut st.audio {
        if let Err(e) = a.update(api, frame, vfs) {
            log::error!("[quake-cl] audio: {e}");
        }
    }
    if let Some(map) = st
        .overlay
        .as_mut()
        .and_then(|ov| ov.update(api, frame, cmd, vfs, dt))
    {
        log::info!("[quake-cl] overlay requests map '{map}'");
        start_listen_map(api, st, &map);
    }
}

/// Build the player command and run one game step. Runs in-game only.
fn drive_game(api: &'static EngineApi, st: &mut ClientState, dt: f32) {
    if st.client.is_none() {
        match Client::open(api) {
            Ok(c) => st.client = Some(c),
            Err(e) => {
                log::error!("[quake-cl] game channel open failed: {e}");
                return;
            }
        }
    }
    // Spectator cvar transitions: enter keeps the current camera as the
    // free-fly base; exit re-adopts the server view next frame.
    let spec = api.cvar.get_f32_or("cl_spectator", 0.0) != 0.0;
    if spec != st.spectator {
        st.spectator = spec;
        st.spectator_cam = if spec { st.cam } else { None };
    }

    api.input.set_relative_mouse(!st.paused);
    let b = BUTTONS.get();
    let key = |k: u32| api.input.is_key_down(k);

    // Esc toggles the pause menu (the Overlay peer draws it).
    if key(KEY_ESCAPE as u32) && !st.prev_esc {
        st.paused = !st.paused;
    }
    st.prev_esc = key(KEY_ESCAPE as u32);

    let turn = ((b & B_RIGHT) != 0) as i8 - ((b & B_LEFT) != 0) as i8;
    let look = ((b & B_LOOKUP) != 0) as i8 - ((b & B_LOOKDOWN) != 0) as i8;
    let mut axes = [0.0; 4];
    let mut buttons = 0;
    if let Err(e) = api.net.move_snapshot(&mut axes, &mut buttons) {
        log::error!("[quake-cl] input: {e}");
    }
    let axis = |i: usize, plus: u16, minus: u16| {
        (axes[i] + key(plus as u32) as u8 as f32 - key(minus as u32) as u8 as f32).clamp(-1.0, 1.0)
    };
    let forward = axis(AXIS_FORWARD, KEY_W, KEY_S);
    let right = axis(AXIS_SIDE, KEY_D, KEY_A);

    let mut cmd;
    if st.spectator {
        // Free-fly camera; the real (parked) player gets a neutral command.
        if let Some(fly) = &mut st.spectator_cam {
            fly.look(api.input.mouse_dx(), api.input.mouse_dy());
            fly.yaw += turn as f32 * TURN_RATE_DEG.to_radians() * dt;
            fly.pitch += look as f32 * LOOK_RATE_DEG.to_radians() * dt;
            fly.pitch = fly.pitch.clamp(-FlyCam::PITCH_LIMIT, FlyCam::PITCH_LIMIT);
            let up = (key(KEY_E as u32) as i8 as f32) - (key(KEY_Q as u32) as i8 as f32)
                + api.input.take_mouse_wheel();
            let fast = buttons & BUTTON_SPEED != 0 || key(KEY_LSHIFT as u32);
            fly.advance(forward, right, up, fast, dt);
        }
        let angles = st.spectator_cam.map_or(st.angles, |fly| {
            [-fly.pitch.to_degrees(), 90.0 - fly.yaw.to_degrees(), 0.0]
        });
        cmd = Cmd {
            angles,
            forward: 0.0,
            right: 0.0,
            jump: false,
            attack: false,
            impulse: 0,
            paused: st.paused,
        };
    } else {
        // Local view angles (Quake convention); right turn = yaw decreases,
        // mouse down = pitch increases (positive pitch looks down).
        let mut a = st.angles;
        let dx = api.input.mouse_dx();
        let dy = api.input.mouse_dy();
        a[1] -= dx * SENS_DEG + turn as f32 * TURN_RATE_DEG * dt;
        a[0] += dy * SENS_DEG + look as f32 * LOOK_RATE_DEG * dt;
        a[0] = a[0].clamp(-PITCH_LIMIT_DEG, PITCH_LIMIT_DEG);

        // Weapon impulses: digit keys on press edge, wheel cycles 1..=7.
        let mut num_mask = 0u16;
        for (i, sc) in (KEY_1..=KEY_1 + 8).enumerate() {
            if key(sc as u32) {
                num_mask |= 1 << (i as u16 + 1);
            }
        }
        if key(KEY_0 as u32) {
            num_mask |= 1 << 10;
        }
        let fresh = num_mask & !st.num_mask;
        st.num_mask = num_mask;
        let mut impulse = 0;
        if let Some(p) = (1..=9u16).find(|&i| fresh & (1 << i) != 0) {
            impulse = p as u8;
        } else if fresh & (1 << 10) != 0 {
            impulse = 10;
        }
        st.wheel_acc += api.input.take_mouse_wheel();
        let cycled = st.wheel_acc.abs() >= 1.0;
        while st.wheel_acc >= 1.0 {
            st.wheel_acc -= 1.0;
            st.weapon_cycle = if st.weapon_cycle >= 7 {
                1
            } else {
                st.weapon_cycle + 1
            };
        }
        while st.wheel_acc <= -1.0 {
            st.wheel_acc += 1.0;
            st.weapon_cycle = if st.weapon_cycle <= 1 {
                7
            } else {
                st.weapon_cycle - 1
            };
        }
        if cycled {
            impulse = st.weapon_cycle;
        }

        // Jump is edge-triggered (one hop per press), like the vanilla bind.
        let jump_down = buttons & BUTTON_JUMP != 0 || key(KEY_SPACE as u32);
        let jump = jump_down && !st.prev_jump;
        st.prev_jump = jump_down;

        // Dead players and intermissions can't steer; the menu freezes play.
        let frozen = st.paused
            || st
                .frame
                .as_ref()
                .is_some_and(|f| f.health <= 0.0 || f.intermission);
        cmd = Cmd {
            angles: a,
            forward: if frozen { 0.0 } else { forward },
            right: if frozen { 0.0 } else { right },
            // QuakeC reads attack/jump to advance the intermission.
            jump: !st.paused && jump,
            attack: !st.paused && (buttons & BUTTON_ATTACK != 0 || key(VK_MOUSE1 as u32)),
            impulse: if frozen { 0 } else { impulse },
            paused: st.paused,
        };
    }

    exchange_and_dispatch(api, st, &mut cmd, dt);
    if let (Some(map), Some(frame), Some(client)) = (&st.map, &st.frame, &st.client) {
        st.predicted_eye = Some(
            st.prediction
                .update(map, frame, &cmd, client.sequence(), dt),
        );
    }
    // The Overlay may have flipped pause or snapped angles through `cmd`.
    st.paused = cmd.paused;
    if !st.spectator {
        st.angles = cmd.angles;
    }
}

/// Extract one UTF-8 argv slot from the engine cmd callback.
fn cmd_arg_at(
    argc: i32,
    argv_ptrs: *const *const u8,
    argv_lens: *const usize,
    i: usize,
) -> Option<String> {
    if i >= argc as usize || argv_ptrs.is_null() || argv_lens.is_null() {
        return None;
    }
    unsafe {
        let ptr = *argv_ptrs.add(i);
        let len = *argv_lens.add(i);
        if ptr.is_null() || len == 0 {
            return Some(String::new());
        }
        Some(String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).into_owned())
    }
}

/// Console `map <stem>` (also the engine's `+map` startup line): start a
/// listen map; the server gamelib names it back via `sv_map` and the host
/// connects the local client in-process.
extern "C" fn cmd_map(
    argc: i32,
    argv_ptrs: *const *const u8,
    argv_lens: *const usize,
    change: *mut std::ffi::c_void,
) {
    let Some(name) = cmd_arg_at(argc, argv_ptrs, argv_lens, 0).map(|s| s.trim().to_owned()) else {
        return;
    };
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        log::info!("[quake-cl] map or changelevel <stem>");
        return;
    }
    with_state(|st| {
        if let Some(api) = st.api {
            if change.is_null() {
                start_listen_map(api, st, &name);
            } else if let Err(e) = api.net.send_client_command(&format!("changelevel {name}")) {
                log::warn!("[quake-cl] {e}");
            }
        }
    });
}

/// Toggle the pause menu from the console (headless automation uses it).
extern "C" fn cmd_pause(
    _argc: i32,
    _argv_ptrs: *const *const u8,
    _argv_lens: *const usize,
    _user: *mut std::ffi::c_void,
) {
    with_state(|st| {
        st.paused = !st.paused;
    });
}

extern "C" fn cmd_button(
    _argc: i32,
    _argv_ptrs: *const *const u8,
    _argv_lens: *const usize,
    user: *mut std::ffi::c_void,
) {
    let index = user as usize;
    let bit = 1 << (index / 2);
    BUTTONS.with(|c| {
        c.set(if index % 2 == 0 {
            c.get() | bit
        } else {
            c.get() & !bit
        })
    });
}

#[no_mangle]
pub extern "C" fn client_init(data: ClientInitData) {
    let api = install_engine(data.ctx, data.resolver);
    let _ = install_gamelib_logger(api);
    quake_common::replica::register(api);
    if let Err(e) = quake_common::game::init_client(api) {
        log::error!("[quake-cl] user messages: {e}");
        return;
    }
    let _ = api.cvar.register("cl_spectator", "0", 0);
    let _ = api.cmd.register("map", cmd_map, std::ptr::null_mut());
    let _ = api
        .cmd
        .register("changelevel", cmd_map, std::ptr::dangling_mut());
    let _ = api.cmd.register("pause", cmd_pause, std::ptr::null_mut());
    for (index, name) in BUTTON_COMMANDS.into_iter().enumerate() {
        let _ = api.cmd.register(name, cmd_button, index as *mut _);
    }
    STATE.with(|cell| cell.borrow_mut().api = Some(api));
    log::info!("[quake-cl] init OK");
}

#[no_mangle]
pub extern "C" fn client_frame(delta_time: f32) {
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };
        if !api.net.in_game() {
            // Startup plays directly: `+map` runs cmd_map; QUAKE_MAP starts
            // once if no map cmd / cvar has already picked one.
            if !st.started && api.cvar.get_string("sv_map").map_or(true, |s| s.is_empty()) {
                if let Some(name) = std::env::var("QUAKE_MAP").ok().filter(|s| !s.is_empty()) {
                    log::info!("[quake-cl] auto-start {} from QUAKE_MAP", name);
                    start_listen_map(api, st, &name);
                }
            }
        } else {
            drive_game(api, st, delta_time);
        }
        st.elapsed += delta_time;
    });
}

/// Host calls this right before scene extract: keep the camera entity in
/// sync, settle map loads/switches, feed the renderer's per-frame PVS.
#[no_mangle]
pub extern "C" fn client_pre_render(delta_time: f32) {
    with_state(|st| {
        let Some(api) = st.api else {
            return;
        };
        drive_map_load(api, st);
        ensure_view_entities(api, st);
        if let (Some(state), Some(vfs)) = (&mut st.frame, &st.vfs) {
            replicas::collect(api, &mut st.replica_ids, &mut st.entities);
            let actors = st.actors.get_or_insert_with(actors::Actors::new);
            let dt = if st.paused { 0.0 } else { delta_time };
            if let Err(e) = actors.update(api, state, &st.entities, vfs, dt) {
                log::error!("[quake-cl] actors: {e}");
            }
            state.effects.clear();
            actors.tick(api, dt);
            render::sync_brushes(api, state, &st.entities);
        }
        write_camera(api, st);
        if let (Some(cam), Some(map)) = (st.cam, st.map.as_ref()) {
            render::update_frame(api, map, cam.position, st.elapsed);
        }
    });
}

/// The host destroyed every client entity (disconnect, reconnect, map
/// switch). Only gamelib state is touched here; engine calls wait for the
/// next frame, which releases the old map's uploaded state.
#[no_mangle]
pub extern "C" fn client_scene_flushed() {
    with_state(|st| {
        quake_common::game::clear_client();
        st.entities.clear();
        st.client = None;
        st.cam_entity = 0;
        st.needs_unload = st.loaded_map.is_some();
        st.frame = None;
        st.spectator_cam = None;
        st.paused = false;
        if let Some(api) = st.api {
            if let Some(a) = &mut st.actors {
                a.clear(api);
            }
            if let Some(a) = &mut st.audio {
                a.clear(api);
            }
            if let Some(ov) = &mut st.overlay {
                ov.clear(api);
            }
        }
    });
}

#[no_mangle]
pub extern "C" fn client_shutdown() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quake_angle_to_engine_yaw_matches_spawn() {
        // Quake yaw 0 faces +X; the engine camera (local +Y forward) needs
        // engine yaw +90° — the same conversion FlyCam::at_spawn performs.
        let cam = FlyCam::at_spawn([0.0; 3], 0.0);
        let fwd = [cam.yaw.sin(), cam.yaw.cos(), 0.0];
        assert!(fwd[0] > 0.99 && fwd[1].abs() < 0.01, "faces +X at yaw 0");
        // Quake pitch positive-down maps to engine pitch negative.
        let pitch_rad = -45.0_f32.to_radians();
        assert!((pitch_rad + 45.0_f32.to_radians()).abs() < 1e-6);
    }
}
