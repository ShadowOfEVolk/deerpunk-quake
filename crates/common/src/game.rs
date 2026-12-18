//! Player-only wire contract shared by the server (sim) and client
//! (renderer) gamelibs, riding native Deerpunk SDK user messages.
//!
//! Both ends talk to the local listen server (single-player client = player
//! slot 0). Input rides the native timed 64-byte [`UserCmd`] channel: the
//! client sends with `api.net.send_usercmd` (every timed cmd is sequenced and
//! stored, `Ok(Throttled)` included; `Err` only refuses — the pending ring is
//! full), and the server consumes it FIFO with `api.net.pop_usercmd`; the
//! engine flushes pending commands and acks automatically. `Cmd` rides
//! surfaced `UserCmd` fields the host preserves through its decode→encode
//! pass: yaw/pitch, forward/side axes, `paused` + `impulse` in spare button
//! bits, roll on the reserved axis. `Server::receive` is nonblocking:
//! `Ok(None)` when the engine has no pending input this pump.
//!
//! [`PlayerState`] is never serialized whole: the server splits it into
//! per-topic messages — a per-tick prediction payload riding the native
//! UserCmd ACK (via `set_usercmd_ack_payload` / `usercmd_ack_payload`, no
//! duplicate sequence inside the bytes), a HUD payload sent on change, and
//! separate one-shot sound/effect/centerprint/changelevel/fixangle and
//! persistent lightstyle messages. One-shots are consumed by `send`
//! (ownership) and by `Client::exchange` (drained queues), so they never
//! replay. Entity replicas are not part of this contract.

use deerpunk_engine_common::network::{
    UserCmd, UserCmdAckRpc, AXIS_COUNT, AXIS_FORWARD, AXIS_RESERVED, AXIS_SIDE, BUTTON_ATTACK,
    BUTTON_JUMP, USERCMD_SIZE,
};
use deerpunk_engine_sdk::EngineApi;
use std::collections::HashMap;
use std::sync::Mutex;

/// Custom UserCmd button bits for Quake-only input, above the engine's 12
/// defined buttons (bits 0..11). The host carries the full `buttons` u64 and
/// the reserved axis through decode/encode, so these survive the host pass.
/// `paused` is bit 12; `impulse` (u8) rides bits 13..20.
const QUAKE_PAUSED: u64 = 1 << 12;
const QUAKE_IMPULSE_SHIFT: u32 = 13;
/// Roll (degrees) on the reserved axis, normalized so a ±90° roll maps to
/// [-1,1] (the axis is a unit fraction).
const ROLL_TO_AXIS: f32 = 90.0;

// ---------------------------------------------------------------------------
// user messages: registration order IS the wire contract
// ---------------------------------------------------------------------------

pub const UM_PLAYER_HUD: &str = "dp_player_hud";
pub const UM_SOUND: &str = "dp_sound";
pub const UM_EFFECT: &str = "dp_effect";
pub const UM_CENTERPRINT: &str = "dp_centerprint";
pub const UM_CHANGELEVEL: &str = "dp_changelevel";
pub const UM_LIGHTSTYLE: &str = "dp_lightstyle";
pub const UM_FIXANGLE: &str = "dp_fixangle";

/// The full registry in registration order. Server and client both call
/// [`register_user_messages`], which walks this exact list, so ids line up.
/// Re-registering a name is a no-op.
const MESSAGES: [(&str, i16); 7] = [
    (UM_PLAYER_HUD, -1), // bincode HudWire
    (UM_SOUND, -1),      // bincode Sound
    (UM_EFFECT, -1),     // bincode Effect (fixed in practice)
    (UM_CENTERPRINT, -1),
    (UM_CHANGELEVEL, -1),
    (UM_LIGHTSTYLE, -1),
    (UM_FIXANGLE, 12), // fixed: 3*f32
];

/// Register every game message, in order. Called by both `Server::open` and
/// [`init_client`]; identical order on both sides is what makes ids match.
pub fn register_user_messages(api: &EngineApi) -> Result<(), String> {
    for (name, size) in MESSAGES {
        api.net.um_register(name, size)?;
    }
    Ok(())
}

/// Variable-length strings on the wire: u16 length prefix + UTF-8, truncated
/// at a char boundary. Decoding rejects short input instead of panicking.
fn encode_str(out: &mut Vec<u8>, s: &str) {
    let s = truncate_utf8(s, 255);
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn decode_str(data: &[u8]) -> Result<String, String> {
    if data.len() < 2 {
        return Err("string message: truncated".into());
    }
    let n = u16::from_le_bytes([data[0], data[1]]) as usize;
    if data.len() < 2 + n {
        return Err("string message: truncated".into());
    }
    String::from_utf8(data[2..2 + n].to_vec()).map_err(|e| format!("string message: {e}"))
}

fn truncate_utf8(s: &str, max: usize) -> &str {
    if s.len() <= max {
        return s;
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn encode<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, String> {
    bincode::serialize(value).map_err(|e| format!("serialize: {e}"))
}
fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    bincode::deserialize(bytes).map_err(|e| format!("deserialize: {e}"))
}

/// Serialized `PredWire` is fixed-size (3×3 f32 + bool); bincode's
/// `deserialize` alone would accept trailing bytes, so callers enforce this.
const PRED_WIRE_LEN: usize = 37;

/// Brush entities the player may be riding, mirrored to the client for
/// prediction. `model = 0` marks an unused slot (slot 0 of the BSP is never
/// a movable brush).
pub const MAX_BRUSHES: usize = 6;

/// Authoritative state of one moving brush (lift/train) the player can stand
/// on, so client prediction can carry the rider. `move_time` is the seconds
/// remaining until the brush's nextthink (`f32::MAX` if unrestricted).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BrushState {
    pub model: u32,
    pub origin: V,
    pub velocity: V,
    pub move_time: f32,
}

/// One brush on the wire: u32 model + 3×f32 origin + 3×f32 velocity + f32
/// move_time, all little-endian using the same bincode layout as PredWire.
const BRUSH_WIRE_LEN: usize = 32;
/// Brush-suffix header: u8 used-count + u32 ground_model.
const BRUSH_EXT_HDR: usize = 5;
/// Full snapshot bound: base PredWire + header + MAX_BRUSHES brushes, well
/// inside the engine's `MAX_GAME_PAYLOAD` for the ACK packet.
const PRED_MAX_LEN: usize = PRED_WIRE_LEN + BRUSH_EXT_HDR + MAX_BRUSHES * BRUSH_WIRE_LEN;

/// Prediction snapshot plus its moving-brush extension: the base [`PredWire`]
/// bincode prefix, then an optional brush suffix. With no brushes and no
/// ground model the payload is exactly the unchanged 37-byte base, so the
/// on-wire size for a normal world never grows.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PredSnapshot {
    pred: PredWire,
    ground_model: u32,
    brushes: [BrushState; MAX_BRUSHES],
}

/// Decode a prediction snapshot (base `PredWire` + optional brush suffix)
/// from an ACK payload: bounded length, bincode-exact base, exact suffix
/// layout, and all finite floats — an invalid pose is never published.
fn decode_pred(bytes: &[u8]) -> Result<PredSnapshot, String> {
    if bytes.len() < PRED_WIRE_LEN || bytes.len() > PRED_MAX_LEN {
        return Err(format!(
            "pred payload: expected {PRED_WIRE_LEN}..={PRED_MAX_LEN} bytes, got {}",
            bytes.len()
        ));
    }
    let pred: PredWire = decode(&bytes[..PRED_WIRE_LEN])?;
    let finite = pred
        .eye
        .iter()
        .chain(&pred.angles)
        .chain(&pred.velocity)
        .all(|v| v.is_finite());
    if !finite {
        return Err("pred payload: non-finite value".into());
    }
    let extra = &bytes[PRED_WIRE_LEN..];
    let mut snapshot = PredSnapshot {
        pred,
        ..Default::default()
    };
    if extra.is_empty() {
        return Ok(snapshot);
    }
    let used = extra[0] as usize;
    if !(1..=MAX_BRUSHES).contains(&used) || extra.len() != BRUSH_EXT_HDR + used * BRUSH_WIRE_LEN {
        return Err("pred payload: invalid brush count or length".into());
    }
    snapshot.ground_model = decode(&extra[1..BRUSH_EXT_HDR])?;
    for (slot, raw) in snapshot
        .brushes
        .iter_mut()
        .zip(extra[BRUSH_EXT_HDR..].chunks_exact(BRUSH_WIRE_LEN))
    {
        *slot = decode(raw)?;
        if slot.model == 0
            || !slot.move_time.is_finite()
            || slot.move_time < 0.0
            || !slot
                .origin
                .iter()
                .chain(&slot.velocity)
                .all(|v| v.is_finite())
        {
            return Err("pred payload: invalid brush".into());
        }
    }
    if snapshot.ground_model != 0
        && (!pred.grounded
            || !snapshot.brushes[..used]
                .iter()
                .any(|b| b.model == snapshot.ground_model))
    {
        return Err("pred payload: missing support brush".into());
    }
    Ok(snapshot)
}

// ---------------------------------------------------------------------------
// shared types
// ---------------------------------------------------------------------------

/// Quake view/velocity vector (degrees/fractions).
pub type V = [f32; 3];

/// Player input for one tick. `angles` are Quake's: pitch positive down, yaw
/// positive counter-clockwise from +X, roll. `forward`/`right` are axis values
/// in -1..1.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Cmd {
    pub angles: V,
    pub forward: f32,
    pub right: f32,
    pub jump: bool,
    pub attack: bool,
    pub impulse: u8,
    pub paused: bool,
}

/// Authoritative player state for the local HUD and prediction, plus the
/// tick's one-shot events. Never serialized whole: the server splits it into
/// per-topic user messages (see the `UM_*` constants).
#[derive(Clone, Debug, Default)]
pub struct PlayerState {
    pub map: String,
    pub eye: V,
    pub angles: V,
    /// QuakeC fixangle event; ordinary snapshots must not undo local mouse turns.
    pub forced_view: Option<V>,
    pub health: f32,
    pub armor: f32,
    pub ammo: f32,
    pub items: u32,
    pub weapon: u32,
    pub weapon_model: String,
    pub weapon_frame: usize,
    pub sounds: Vec<Sound>,
    pub effects: Vec<Effect>,
    pub message: String,
    pub changelevel: String,
    pub kills: i32,
    pub total: i32,
    pub secrets: i32,
    pub intermission: bool,
    /// Active dynamic QC lightstyles for this tick: `(style index, pattern)`.
    pub styles: Vec<(usize, String)>,
    /// Sequence of the last UserCmd the server applied to produce this state;
    /// the client pairs its replayed input history with it.
    pub ack: u32,
    /// Authoritative player velocity (world units/sec).
    pub velocity: V,
    /// Whether the player is on the ground this tick (view bob / footstep anim).
    pub grounded: bool,
    /// Moving brush entities the player may be riding, in slot order; slots
    /// with `model == 0` are unused (world spawn slots stay zero).
    pub brushes: [BrushState; MAX_BRUSHES],
    /// Brush model the player is standing on (`0` = world or none).
    pub ground_model: u32,
}

/// Per-tick authoritative prediction snapshot: eye/angles/velocity/grounded.
/// The producing cmd's sequence is the ACK packet's `ack_sequence` — never
/// duplicated inside these bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
struct PredWire {
    eye: V,
    angles: V,
    velocity: V,
    grounded: bool,
}

/// Persistent HUD payload, sent on change.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
struct HudWire {
    map: String,
    health: f32,
    armor: f32,
    ammo: f32,
    items: u32,
    weapon: u32,
    weapon_model: String,
    weapon_frame: usize,
    kills: i32,
    total: i32,
    secrets: i32,
    intermission: bool,
}

impl PlayerState {
    fn hud(&self) -> HudWire {
        HudWire {
            map: self.map.clone(),
            health: self.health,
            armor: self.armor,
            ammo: self.ammo,
            items: self.items,
            weapon: self.weapon,
            weapon_model: self.weapon_model.clone(),
            weapon_frame: self.weapon_frame,
            kills: self.kills,
            total: self.total,
            secrets: self.secrets,
            intermission: self.intermission,
        }
    }
    fn pred(&self) -> PredWire {
        PredWire {
            eye: self.eye,
            angles: self.angles,
            velocity: self.velocity,
            grounded: self.grounded,
        }
    }

    /// Encode the prediction snapshot with its brush extension. The 37-byte
    /// bincode base is sent unchanged when no brushes and no ground model are
    /// riding this tick.
    fn encode_pred(&self) -> Result<Vec<u8>, String> {
        let used = self
            .brushes
            .iter()
            .position(|b| b.model == 0)
            .unwrap_or(MAX_BRUSHES);
        if used == 0 {
            return encode(&self.pred());
        }
        let mut bytes = Vec::with_capacity(PRED_WIRE_LEN + BRUSH_EXT_HDR + used * BRUSH_WIRE_LEN);
        bincode::serialize_into(&mut bytes, &self.pred()).map_err(|e| e.to_string())?;
        bytes.push(used as u8);
        bytes.extend_from_slice(&self.ground_model.to_le_bytes());
        for b in &self.brushes[..used] {
            bincode::serialize_into(&mut bytes, b).map_err(|e| e.to_string())?;
        }
        Ok(bytes)
    }
}

/// A one-shot sound event (externally-visual only; the sim owns truth).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Sound {
    pub name: String,
    pub origin: V,
    pub volume: f32,
    pub attenuation: f32,
    pub entity: usize,
    pub channel: i32,
}

/// A one-shot particle effect event.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Effect {
    pub origin: V,
    pub kind: u8,
    pub count: u8,
    pub color: u8,
}

/// Frame delta → timed UserCmd duration in microseconds. Timed cmds require
/// `1..=MAX`; a negative/NaN/huge dt clamps into that range (saturating cast).
fn duration_us(dt: f32) -> u32 {
    ((dt * 1_000_000.0).round() as u32).clamp(1, UserCmd::MAX_DURATION_US)
}

/// Pack a `Cmd` into the native UserCmd. Everything rides surfaced `UserCmd`
/// fields the host preserves through decode→encode: yaw `=angles[1]`,
/// pitch `=angles[0]`, forward/side axes, `paused`+`impulse` in spare button
/// bits, roll (normalized) on the reserved axis. The engine assigns the
/// sequence on delivery, so it always goes out as 0 here.
fn pack_cmd(cmd: &Cmd, duration_us: u32) -> [u8; USERCMD_SIZE] {
    let mut uc = UserCmd {
        yaw: cmd.angles[1],
        pitch: cmd.angles[0],
        buttons: 0,
        axes: [0.0; AXIS_COUNT],
        duration_us,
        ..UserCmd::default()
    };
    uc.axes[AXIS_FORWARD] = cmd.forward;
    uc.axes[AXIS_SIDE] = cmd.right;
    uc.axes[AXIS_RESERVED] = (cmd.angles[2] / ROLL_TO_AXIS).clamp(-1.0, 1.0);
    if cmd.jump {
        uc.buttons |= BUTTON_JUMP;
    }
    if cmd.attack {
        uc.buttons |= BUTTON_ATTACK;
    }
    if cmd.paused {
        uc.buttons |= QUAKE_PAUSED;
    }
    uc.buttons |= u64::from(cmd.impulse) << QUAKE_IMPULSE_SHIFT;
    uc.encode()
}

/// Rebuild a `Cmd` from a decoded `UserCmd` (as popped from the engine's
/// pending ring). Public: prediction replay unpacks the same wire packets.
pub fn unpack_cmd(uc: &UserCmd) -> Cmd {
    let buttons = uc.buttons;
    Cmd {
        angles: [uc.pitch, uc.yaw, uc.axes[AXIS_RESERVED] * ROLL_TO_AXIS],
        forward: uc.axes[AXIS_FORWARD],
        right: uc.axes[AXIS_SIDE],
        jump: buttons & BUTTON_JUMP != 0,
        attack: buttons & BUTTON_ATTACK != 0,
        impulse: ((buttons >> QUAKE_IMPULSE_SHIFT) & 0xFF) as u8,
        paused: buttons & QUAKE_PAUSED != 0,
    }
}

// ---------------------------------------------------------------------------
// server side
// ---------------------------------------------------------------------------

/// Server side of the local exchange: publishes input to the sim and the
/// authoritative [`PlayerState`] back to the single-player client (slot 0)
/// as user messages.
pub struct Server {
    api: &'static EngineApi,
    /// Sequence of the last usercmd popped, echoed back as `PlayerState::ack`.
    ack: u32,
    /// Last centerprint sent; a persistent message only ships on change.
    last_message: Option<String>,
    /// Last HUD payload bytes sent; a persistent snapshot only ships on change.
    last_hud: Option<Vec<u8>>,
    /// Lightstyles already sent: style → pattern. A style only ships when its
    /// pattern changes; styles absent from a tick's list keep the old value.
    styles: HashMap<usize, String>,
}

impl Server {
    /// Wrap the engine SDK handle and register the game user messages. Call
    /// once in `server_init`; the registration order must match the client's,
    /// which [`register_user_messages`] guarantees.
    pub fn open(api: &'static EngineApi) -> Result<Self, String> {
        register_user_messages(api)?;
        Ok(Server {
            api,
            ack: 0,
            last_message: None,
            last_hud: None,
            styles: HashMap::new(),
        })
    }

    /// Nonblocking: pops one queued timed UserCmd for the local player
    /// (slot 0, FIFO oldest first) and returns it with its simulated duration
    /// in seconds, or `Ok(None)` when the engine has no pending input this
    /// pump. The popped cmd's sequence is recorded as the game ack echoed in
    /// [`PlayerState::ack`], naming exactly the cmd the state produced from.
    pub fn receive(&mut self) -> Result<Option<(Cmd, f32)>, String> {
        match self.api.net.pop_usercmd(0)? {
            Some(uc) => {
                self.ack = uc.sequence;
                Ok(Some((unpack_cmd(&uc), uc.duration_secs())))
            }
            None => Ok(None),
        }
    }

    /// Split `state` into per-topic user messages for the local client
    /// (slot 0). Prediction data ships every tick; HUD and lightstyles only
    /// on change. One-shot events (sounds, effects, fixangle, changelevel,
    /// and a changed centerprint) are consumed here — the caller builds a
    /// fresh `PlayerState` per tick and must not re-send this one.
    pub fn send(&mut self, state: PlayerState) -> Result<(), String> {
        // The prediction snapshot rides the native ACK packet for the popped
        // sequence; with no cmd popped yet there is no ack to attach to, and
        // the client never sees a fake pre-input state.
        if self.ack != 0 {
            let bytes = state.encode_pred()?;
            self.api.net.set_usercmd_ack_payload(0, self.ack, &bytes)?;
        }

        let hud = state.hud();
        let hud_bytes = encode(&hud)?;
        if self.last_hud.as_deref() != Some(hud_bytes.as_slice()) {
            self.api.net.um_send_slot(0, UM_PLAYER_HUD, &hud_bytes)?;
            self.last_hud = Some(hud_bytes);
        }

        for sound in state.sounds {
            let sound = Sound {
                name: truncate_utf8(&sound.name, 255).to_string(),
                ..sound
            };
            self.api.net.um_send_slot(0, UM_SOUND, &encode(&sound)?)?;
        }
        for effect in state.effects {
            self.api.net.um_send_slot(0, UM_EFFECT, &encode(&effect)?)?;
        }
        if let Some(view) = state.forced_view {
            self.api.net.um_send_slot(0, UM_FIXANGLE, &encode(&view)?)?;
        }
        if !state.changelevel.is_empty() {
            let mut bytes = Vec::new();
            encode_str(&mut bytes, &state.changelevel);
            self.api.net.um_send_slot(0, UM_CHANGELEVEL, &bytes)?;
        }
        if self.last_message.as_deref().unwrap_or_default() != state.message {
            let mut bytes = Vec::new();
            encode_str(&mut bytes, &state.message);
            self.api.net.um_send_slot(0, UM_CENTERPRINT, &bytes)?;
            self.last_message = Some(state.message);
        }
        for (style, pattern) in state.styles {
            let pattern = truncate_utf8(&pattern, 255).to_string();
            if self.styles.get(&style) != Some(&pattern) {
                let mut bytes = Vec::new();
                bytes.extend_from_slice(&(style as u32).to_le_bytes());
                encode_str(&mut bytes, &pattern);
                self.api.net.um_send_slot(0, UM_LIGHTSTYLE, &bytes)?;
                self.styles.insert(style, pattern);
            }
        }
        Ok(())
    }

    /// Drop change-detection caches on a level restart so stale old-map
    /// persistent state (centerprint, lightstyles, HUD) re-syncs fresh.
    pub fn reset(&mut self) {
        self.ack = 0;
        self.last_message = None;
        self.last_hud = None;
        self.styles.clear();
    }
}

// ---------------------------------------------------------------------------
// client side
// ---------------------------------------------------------------------------

/// Everything the client hooks have received since the last `exchange`.
/// Hooks run on the engine's net thread path, so this lives behind a global
/// mutex keyed by nothing (single-player = one client).
#[derive(Default)]
struct Rx {
    hud: HudWire,
    /// Last valid authoritative snapshot paired with the ACK sequence that
    /// produced it; `None` until the first payload decodes, so no fake zero
    /// state is ever published and a pose is never stamped with a newer ack.
    pred: Option<(u32, PredSnapshot)>,
    message: String,
    changelevel: Option<String>,
    fixangle: Option<V>,
    sounds: Vec<Sound>,
    effects: Vec<Effect>,
    styles: Vec<(usize, String)>,
    /// Set by every hook; `exchange` returns `None` while clear.
    dirty: bool,
}

static RX: Mutex<Option<Rx>> = Mutex::new(None);

fn rx_apply(f: impl FnOnce(&mut Rx)) {
    let mut guard = RX.lock().unwrap();
    let rx = guard.get_or_insert_with(Rx::default);
    f(rx);
    rx.dirty = true;
}

extern "C" fn hook_player_hud(_name: *const u8, _len: usize, data: *const u8, len: usize) {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    if let Ok(hud) = decode::<HudWire>(bytes) {
        rx_apply(|rx| rx.hud = hud);
    }
}

extern "C" fn hook_sound(_name: *const u8, _len: usize, data: *const u8, len: usize) {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    if let Ok(sound) = decode::<Sound>(bytes) {
        rx_apply(|rx| rx.sounds.push(sound));
    }
}

extern "C" fn hook_effect(_name: *const u8, _len: usize, data: *const u8, len: usize) {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    if let Ok(effect) = decode::<Effect>(bytes) {
        rx_apply(|rx| rx.effects.push(effect));
    }
}

extern "C" fn hook_centerprint(_name: *const u8, _len: usize, data: *const u8, len: usize) {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    if let Ok(message) = decode_str(bytes) {
        rx_apply(|rx| rx.message = message);
    }
}

extern "C" fn hook_changelevel(_name: *const u8, _len: usize, data: *const u8, len: usize) {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    if let Ok(map) = decode_str(bytes) {
        rx_apply(|rx| rx.changelevel = Some(map));
    }
}

/// Lightstyle payload: u32 style LE, u16 length, UTF-8 pattern (hand-decoded,
/// not bincode — mirrors `Server::send`'s writer).
extern "C" fn hook_lightstyle(_name: *const u8, _len: usize, data: *const u8, len: usize) {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    if bytes.len() < 6 {
        return;
    }
    let style = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if let Ok(pattern) = decode_str(&bytes[4..]) {
        rx_apply(|rx| {
            if let Some((_, old)) = rx.styles.iter_mut().find(|(id, _)| *id == style) {
                *old = pattern;
            } else {
                rx.styles.push((style, pattern));
            }
        });
    }
}

extern "C" fn hook_fixangle(_name: *const u8, _len: usize, data: *const u8, len: usize) {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    if let Ok(view) = decode::<V>(bytes) {
        rx_apply(|rx| rx.fixangle = Some(view));
    }
}

/// Register the game user messages and install the client hooks. The parent
/// calls this at `client_init`; the hooks feed [`Client::exchange`].
pub fn init_client(api: &'static EngineApi) -> Result<(), String> {
    register_user_messages(api)?;
    api.net.um_hook(UM_PLAYER_HUD, hook_player_hud)?;
    api.net.um_hook(UM_SOUND, hook_sound)?;
    api.net.um_hook(UM_EFFECT, hook_effect)?;
    api.net.um_hook(UM_CENTERPRINT, hook_centerprint)?;
    api.net.um_hook(UM_CHANGELEVEL, hook_changelevel)?;
    api.net.um_hook(UM_LIGHTSTYLE, hook_lightstyle)?;
    api.net.um_hook(UM_FIXANGLE, hook_fixangle)?;
    Ok(())
}

/// Drop all received client state on a scene flush, so a level change never
/// leaks old-map messages into the new scene.
pub fn clear_client() {
    *RX.lock().unwrap() = None;
}

/// One-shot input held across an actual send refusal: the engine stores
/// every timed cmd it accepts (`Ok(Sent)` *and* `Ok(Throttled)`), so only
/// `Err` (pending ring full) loses input — a press that fell on a refused
/// frame (attack/jump) or a queued impulse stays latched and rides the
/// next accepted cmd, so repeats re-latch cleanly.
#[derive(Clone, Debug, Default)]
pub struct Latch {
    attack: bool,
    jump: bool,
    impulse: Option<u8>,
}

impl Latch {
    /// Fold `cmd`'s one-shot input in and return the effective cmd to send —
    /// attack/jump/impulse come from the latch, everything else from `cmd`.
    pub fn fold(&mut self, cmd: &Cmd) -> Cmd {
        let mut out = cmd.clone();
        self.attack |= cmd.attack;
        self.jump |= cmd.jump;
        if cmd.impulse != 0 {
            self.impulse = Some(cmd.impulse);
        }
        out.attack = self.attack;
        out.jump = self.jump;
        out.impulse = self.impulse.unwrap_or(0);
        out
    }

    /// Acknowledge the outcome of the last send: `sent` (the engine accepted
    /// the folded cmd, throttled or not) clears the latch — accepted input is
    /// never repeated; `false` (refused) keeps it for the next attempt.
    pub fn settle(&mut self, sent: bool) {
        if sent {
            self.attack = false;
            self.jump = false;
            self.impulse = None;
        }
    }
}

/// Client side: sends native UserCmd input each frame and drains the server's
/// user messages (accumulated by the [`init_client`] hooks) into a
/// [`PlayerState`].
pub struct Client {
    api: &'static EngineApi,
    latch: Latch,
    /// Last send attempt was accepted; failure logging only on transition.
    send_ok: bool,
    /// Last ACK sequence whose payload we consumed; fetched again only when
    /// the engine's ack advances, so each snapshot is read exactly once.
    ack: u32,
}

impl Client {
    /// Wrap the engine SDK handle. Call once at first in-game frame; the
    /// engine times usercmd delivery itself, so map switches need no re-open.
    pub fn open(api: &'static EngineApi) -> Result<Self, String> {
        Ok(Client {
            api,
            latch: Latch::default(),
            send_ok: true,
            ack: 0,
        })
    }

    /// Nonblocking: queues `cmd` as a timed native UserCmd covering `dt`
    /// seconds (clamped to the engine's `1..=MAX_DURATION_US`) and returns
    /// the latest authoritative [`PlayerState`] plus any one-shot events
    /// that arrived since the last call, or `Ok(None)` when nothing arrived
    /// this pump. A zero/negative/nonfinite `dt` skips the send (the
    /// one-shot latch is kept for the next real frame); a refused send
    /// keeps the latch too, but received state/events are still drained
    /// and returned so prediction never stalls on the ack. Refusals are
    /// warned once here (log); the caller never sees a per-frame error.
    pub fn exchange(&mut self, cmd: &Cmd, dt: f32) -> Result<Option<PlayerState>, String> {
        let send = self.latch.fold(cmd);
        let mut refused = None;
        if dt.is_finite() && dt > 0.0 {
            match self.api.net.send_usercmd(&pack_cmd(&send, duration_us(dt))) {
                Ok(_) => self.latch.settle(true),
                Err(e) => refused = Some(e),
            }
        }
        if refused.is_some() == self.send_ok {
            self.send_ok = refused.is_none();
            if let Some(e) = refused {
                log::warn!("quake: usercmd send refused: {e}");
            }
        }

        // Fetch the server's prediction snapshot each time the ACK advances;
        // the producing sequence is the ack itself, not bytes in the payload.
        // Decode happens outside the RX lock; an invalid payload or a getter
        // error is propagated (each ack advances once, so it is not re-logged
        // or re-fetched next frame).
        let ack = self.api.net.usercmd_ack();
        let mut fresh = None;
        if ack != self.ack && ack != 0 {
            self.ack = ack;
            let mut buf = [0u8; UserCmdAckRpc::MAX_GAME_PAYLOAD];
            let n = self.api.net.usercmd_ack_payload(ack, &mut buf)?;
            if n != 0 {
                fresh = Some((ack, decode_pred(&buf[..n])?));
            }
        }

        let mut guard = RX.lock().unwrap();
        let Some(rx) = guard.as_mut() else {
            return Ok(None);
        };
        if let Some(pair) = fresh {
            rx.pred = Some(pair);
            rx.dirty = true;
        }
        if !rx.dirty {
            // No state this pump; a send refusal was already warned above —
            // returning the same error every frame would flood the caller.
            return Ok(None);
        }
        // Nothing is published until the first valid pose arrived; HUD-only
        // pumps keep the latch so the first real snapshot carries it. The
        // pose and its ack always come from the same stored pair.
        let Some((pred_ack, pred)) = rx.pred else {
            return Ok(None);
        };
        rx.dirty = false;
        let hud = rx.hud.clone();
        let state = PlayerState {
            map: hud.map,
            health: hud.health,
            armor: hud.armor,
            ammo: hud.ammo,
            items: hud.items,
            weapon: hud.weapon,
            weapon_model: hud.weapon_model,
            weapon_frame: hud.weapon_frame,
            kills: hud.kills,
            total: hud.total,
            secrets: hud.secrets,
            intermission: hud.intermission,
            eye: pred.pred.eye,
            angles: pred.pred.angles,
            velocity: pred.pred.velocity,
            grounded: pred.pred.grounded,
            brushes: pred.brushes,
            ground_model: pred.ground_model,
            ack: pred_ack,
            forced_view: rx.fixangle.take(),
            sounds: std::mem::take(&mut rx.sounds),
            effects: std::mem::take(&mut rx.effects),
            message: rx.message.clone(),
            changelevel: rx.changelevel.take().unwrap_or_default(),
            styles: rx.styles.clone(),
        };
        Ok(Some(state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cmd() -> Cmd {
        Cmd {
            angles: [10.0, 45.0, -3.0],
            forward: 1.0,
            right: 0.5,
            jump: true,
            attack: false,
            impulse: 7,
            paused: true,
        }
    }

    #[test]
    fn timed_packet_duration_bounds() {
        // exchange() only sends for dt > 0 (finite), so duration_us maps a
        // valid dt into the engine's timed range; an oversized dt clamps to
        // MAX (100 ms).
        assert_eq!(duration_us(1.0 / 1_000_000.0), 1);
        assert_eq!(duration_us(0.0556), 55_600);
        assert_eq!(duration_us(0.1), UserCmd::MAX_DURATION_US);
        assert_eq!(duration_us(1000.0), UserCmd::MAX_DURATION_US);
    }

    #[test]
    fn cmd_survives_host_decode_encode() {
        let cmd = sample_cmd();
        let buf = pack_cmd(&cmd, 8_000);
        // The host decodes our bytes then re-encodes its UserCmd struct; only
        // surfaced fields survive (the reserved pad/extra bytes do not).
        let host = UserCmd::decode(&buf).expect("engine rejects our usercmd");
        // The packet rides as a timed cmd covering its dt; the sequence is
        // the engine's, so it goes out as 0.
        assert!(host.is_timed());
        assert_eq!(host.duration_us, 8_000);
        assert_eq!(host.duration_secs(), 0.008);
        assert_eq!(host.sequence, 0);
        assert_eq!(host.yaw, cmd.angles[1]);
        assert_eq!(host.pitch, cmd.angles[0]);
        assert!(host.buttons & BUTTON_JUMP != 0);
        assert!(host.buttons & BUTTON_ATTACK == 0);
        assert_eq!(host.axes[AXIS_FORWARD], cmd.forward);
        assert_eq!(host.axes[AXIS_SIDE], cmd.right);
        assert!((host.axes[AXIS_RESERVED] * ROLL_TO_AXIS - cmd.angles[2]).abs() < 1e-3);
        // The server pops the decoded UserCmd, so our unpacker must recover
        // every Cmd field from surfaced fields alone.
        let back = unpack_cmd(&host);
        assert_eq!(back.forward, cmd.forward);
        assert_eq!(back.right, cmd.right);
        assert_eq!(back.jump, cmd.jump);
        assert_eq!(back.attack, cmd.attack);
        assert_eq!(back.impulse, cmd.impulse);
        assert_eq!(back.paused, cmd.paused);
        assert!((back.angles[2] - cmd.angles[2]).abs() < 1e-3); // roll: f32 rescale
    }

    #[test]
    fn registry_has_no_duplicate_names() {
        // Duplicate names would silently reuse ids and desync the two sides'
        // intended payloads for a given id.
        let mut names: Vec<&str> = MESSAGES.iter().map(|(n, _)| *n).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), MESSAGES.len());
    }

    #[test]
    fn hud_and_pred_roundtrip() {
        let state = PlayerState {
            map: "start".to_string(),
            health: 100.0,
            weapon_model: "progs/garg.mdl".to_string(),
            styles: vec![(1, "mmmm".to_string())],
            ..PlayerState::default()
        };
        let hud: HudWire = decode(&encode(&state.hud()).unwrap()).unwrap();
        assert_eq!(hud, state.hud());
        assert_eq!(hud.map, "start");
        // The pred snapshot rides the native ACK packet: bounded by
        // MAX_GAME_PAYLOAD, no sequence duplicated inside the bytes, and the
        // decoded payload's lifetime is tied to the packet.
        let bytes = state.encode_pred().unwrap();
        assert_eq!(bytes.len(), PRED_WIRE_LEN);
        assert!(bytes.len() <= UserCmdAckRpc::MAX_GAME_PAYLOAD);
        let ack = UserCmdAckRpc {
            ack_sequence: 17,
            server_tick: 5,
            position: Some([1.0, 2.0, 3.0]),
        };
        let packet = ack.encode_packet_with_payload(&bytes).unwrap();
        let (rpc, payload) = UserCmdAckRpc::decode_packet_with_payload(&packet).unwrap();
        assert_eq!(rpc, ack);
        assert_eq!(payload, bytes.as_slice());
        assert_eq!(decode_pred(payload).unwrap().pred, state.pred());

        // Trailing bytes, truncation and non-finite floats are all rejected:
        // bincode alone would happily ignore trailing bytes.
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(decode_pred(&bad).is_err());
        assert!(decode_pred(&bytes[..36]).is_err());
        let mut nan = bytes.clone();
        nan[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode_pred(&nan).is_err());
    }

    #[test]
    fn pred_brush_suffix_roundtrip_and_bounds() {
        // Brushless + no ground model: the payload stays the unchanged base.
        let empty = PlayerState::default();
        assert_eq!(empty.encode_pred().unwrap().len(), PRED_WIRE_LEN);

        let mut state = PlayerState {
            grounded: true,
            ground_model: 12,
            ..Default::default()
        };
        state.brushes[0] = BrushState {
            model: 12,
            origin: [16.0, -8.0, 24.0],
            velocity: [0.0, 64.0, 0.0],
            move_time: f32::MAX,
        };
        state.brushes[1] = BrushState {
            model: 13,
            origin: [1.0, 2.0, 3.0],
            velocity: [4.0, 5.0, 6.0],
            move_time: 0.5,
        };
        let bytes = state.encode_pred().unwrap();
        assert_eq!(
            bytes.len(),
            PRED_WIRE_LEN + BRUSH_EXT_HDR + 2 * BRUSH_WIRE_LEN
        );
        assert!(bytes.len() <= UserCmdAckRpc::MAX_GAME_PAYLOAD);

        let snap = decode_pred(&bytes).unwrap();
        assert_eq!(snap.pred, state.pred());
        assert_eq!(snap.ground_model, 12);
        let mut missing = bytes.clone();
        missing[PRED_WIRE_LEN + 1] = 99;
        assert!(decode_pred(&missing).is_err());
        assert_eq!(snap.brushes[0], state.brushes[0]);
        assert_eq!(snap.brushes[1], state.brushes[1]);
        // Unused slots decode to zeroed (model 0) entries.
        assert!(snap.brushes[2..]
            .iter()
            .all(|b| *b == BrushState::default()));

        // Full house stays within the payload bound and roundtrips.
        let mut full = PlayerState::default();
        for (i, b) in full.brushes.iter_mut().enumerate() {
            b.model = (i as u32) + 1;
            b.origin = [i as f32; 3];
            b.velocity = [1.0; 3];
            b.move_time = 1.0;
        }
        let bytes = full.encode_pred().unwrap();
        assert_eq!(bytes.len(), PRED_MAX_LEN);
        let snap = decode_pred(&bytes).unwrap();
        assert_eq!(snap.brushes, full.brushes);

        // Invalid suffixes are rejected: bad count, wrong length, NaN brush.
        let mut bad = bytes.clone();
        bad[PRED_WIRE_LEN] = (MAX_BRUSHES + 1) as u8;
        assert!(decode_pred(&bad).is_err());
        assert!(decode_pred(&bytes[..bytes.len() - 1]).is_err());
        let mut nan = full.encode_pred().unwrap();
        let at = PRED_WIRE_LEN + BRUSH_EXT_HDR + 4;
        nan[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(decode_pred(&nan).is_err());
    }

    #[test]
    fn string_messages_roundtrip_and_bound() {
        let mut buf = Vec::new();
        encode_str(&mut buf, "hello");
        assert_eq!(decode_str(&buf).unwrap(), "hello");
        assert_eq!(buf.len(), 2 + 5);

        // A 300-char multibyte string truncates inside the 255-byte bound at
        // a char boundary and still decodes.
        let long = "é".repeat(200);
        let mut buf = Vec::new();
        encode_str(&mut buf, &long);
        assert!(buf.len() <= 2 + 255);
        let back = decode_str(&buf).unwrap();
        assert!(back.chars().all(|c| c == 'é'));
        assert!(!back.is_empty());

        assert!(decode_str(&[0, 9, b'a']).is_err());
    }

    #[test]
    fn lightstyle_layout_roundtrip() {
        // The server's writer and the client's decoder must agree on layout.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        encode_str(&mut bytes, "mmnmmomm");
        assert_eq!(&bytes[..4], &3u32.to_le_bytes());
        assert_eq!(decode_str(&bytes[4..]).unwrap(), "mmnmmomm");
    }

    #[test]
    fn latch_keeps_one_shots_only_across_refusal() {
        let mut latch = Latch::default();
        // A press that lands on a refused send must not be lost.
        let out = latch.fold(&Cmd {
            jump: true,
            attack: true,
            impulse: 7,
            ..Cmd::default()
        });
        assert!(out.jump && out.attack);
        assert_eq!(out.impulse, 7);
        // Refused: everything stays latched even though the raw input has
        // already gone quiet.
        latch.settle(false);
        let out = latch.fold(&Cmd::default());
        assert!(out.jump && out.attack);
        assert_eq!(out.impulse, 7);
        // Accepted (Sent or Throttled — the engine stores the cmd either
        // way): the latch clears, so the input is not repeated and a later
        // input starts fresh.
        latch.settle(true);
        let out = latch.fold(&Cmd::default());
        assert!(!out.jump && !out.attack);
        assert_eq!(out.impulse, 0);
        // A repeat press of the same impulse re-latches (not swallowed).
        latch.fold(&Cmd {
            impulse: 7,
            ..Cmd::default()
        });
        assert_eq!(latch.fold(&Cmd::default()).impulse, 7);
        latch.settle(true);
        assert_eq!(latch.fold(&Cmd::default()).impulse, 0);
        // A throttled-but-accepted send also clears the latch: no repeats.
        latch.fold(&Cmd {
            impulse: 7,
            ..Cmd::default()
        });
        latch.settle(true);
        assert_eq!(latch.fold(&Cmd::default()).impulse, 0);
    }
}
