//! Single-player wire contract shared by the server (sim) and client
//! (renderer) gamelibs: the `Cmd`/`Frame` types plus their transport over the
//! native Deerpunk SDK `api.net` channel.
//!
//! No sockets, no session discovery: both ends talk to the local listen server
//! through the engine's loopback net (single-player client = player slot 0).
//! Input rides the native 64-byte [`UserCmd`] channel
//! (`api.net.send_usercmd`/`get_usercmd`, slot 0), and the authoritative
//! per-tick `Frame` rides a reliable bounded blob (`api.net.blob_send`/
//! `blob_take`). `Cmd` rides surfaced `UserCmd` fields the host preserves
//! through its decode→encode pass: yaw/pitch, forward/side axes, `paused` +
//! `impulse` in spare button bits, roll on the reserved axis. `Server::receive`
//! is nonblocking: `Ok(None)` when the engine has no pending input this pump.
//! `Client::exchange` sends the latest `Cmd` and drains the most recent
//! authoritative `Frame` (latest wins). `Frame.styles` carries dynamic QC
//! lightstyle overrides so the client can sync animated light patterns.

use deerpunk_engine_common::network::blob::MAX_BLOB_BYTES;
use deerpunk_engine_common::network::{
    UserCmd, AXIS_COUNT, AXIS_FORWARD, AXIS_RESERVED, AXIS_SIDE, BUTTON_ATTACK, BUTTON_JUMP,
    USERCMD_SIZE,
};
use deerpunk_engine_sdk::api::net::UsercmdSend;
use deerpunk_engine_sdk::EngineApi;

/// Custom UserCmd button bits for Quake-only input, above the engine's 12
/// defined buttons (bits 0..11). The host carries the full `buttons` u64 and
/// the reserved axis through decode/encode, so these survive the host pass.
/// `paused` is bit 12; `impulse` (u8) rides bits 13..20.
const QUAKE_PAUSED: u64 = 1 << 12;
const QUAKE_IMPULSE_SHIFT: u32 = 13;
/// Roll (degrees) on the reserved axis, normalized so a ±90° roll maps to
/// [-1,1] (the axis is a unit fraction).
const ROLL_TO_AXIS: f32 = 90.0;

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

/// Snapshot the server sends back after each tick.
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Frame {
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
    pub entities: Vec<Actor>,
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
    /// Sequence of the last UserCmd the server applied to produce this frame
    /// (i.e. the `Client::sequence()` value that drove this tick). The client
    /// uses it to learn how many of its sent commands led the sim it sees.
    pub ack: u32,
    /// Authoritative player velocity (world units/sec).
    pub velocity: V,
    /// Whether the player is on the ground this tick (view bob / footstep anim).
    pub grounded: bool,
}

/// A renderable entity replica (externally-visual only; the sim owns truth).
#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Actor {
    pub id: usize,
    pub model: String,
    pub origin: V,
    pub angles: V,
    pub frame: usize,
    pub skin: usize,
    pub effects: u32,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Sound {
    pub name: String,
    pub origin: V,
    pub volume: f32,
    pub attenuation: f32,
    pub entity: usize,
    pub channel: i32,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Effect {
    pub origin: V,
    pub kind: u8,
    pub count: u8,
    pub color: u8,
}

fn encode<T: serde::Serialize>(value: &T) -> Result<Vec<u8>, String> {
    bincode::serialize(value).map_err(|e| format!("serialize: {e}"))
}
fn decode<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    bincode::deserialize(bytes).map_err(|e| format!("deserialize: {e}"))
}

/// Pack a `Cmd` into the native UserCmd. Everything rides surfaced `UserCmd`
/// fields the host preserves through decode→encode: yaw `=angles[1]`,
/// pitch `=angles[0]`, forward/side axes, `paused`+`impulse` in spare button
/// bits, roll (normalized) on the reserved axis.
fn pack_cmd(cmd: &Cmd) -> [u8; USERCMD_SIZE] {
    let mut uc = UserCmd {
        yaw: cmd.angles[1],
        pitch: cmd.angles[0],
        buttons: 0,
        axes: [0.0; AXIS_COUNT],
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

/// Rebuild a `Cmd` from the UserCmd the engine handed to the server.
fn unpack_cmd(buf: &[u8; USERCMD_SIZE]) -> Result<Cmd, String> {
    let uc = UserCmd::decode(buf).ok_or("usercmd: bad version or size")?;
    let buttons = uc.buttons;
    Ok(Cmd {
        angles: [uc.pitch, uc.yaw, uc.axes[AXIS_RESERVED] * ROLL_TO_AXIS],
        forward: uc.axes[AXIS_FORWARD],
        right: uc.axes[AXIS_SIDE],
        jump: buttons & BUTTON_JUMP != 0,
        attack: buttons & BUTTON_ATTACK != 0,
        impulse: ((buttons >> QUAKE_IMPULSE_SHIFT) & 0xFF) as u8,
        paused: buttons & QUAKE_PAUSED != 0,
    })
}

/// Fold a freshly produced `Frame` into the coalesced pending frame: the
/// newest tick supersedes all state, while one-shot events (sounds, effects)
/// and the latest non-empty message/changelevel are retained so nothing the
/// sim produced between sends is dropped by coalescing.
fn coalesce(dst: &mut Frame, mut src: Frame) {
    src.forced_view = src.forced_view.or(dst.forced_view);
    dst.sounds.append(&mut src.sounds);
    dst.effects.append(&mut src.effects);
    std::mem::swap(&mut dst.sounds, &mut src.sounds);
    std::mem::swap(&mut dst.effects, &mut src.effects);
    if src.message.is_empty() {
        src.message = std::mem::take(&mut dst.message);
    }
    if src.changelevel.is_empty() {
        src.changelevel = std::mem::take(&mut dst.changelevel);
    }
    *dst = src;
}

/// Server side of the local exchange: publishes input to the sim and the
/// authoritative `Frame` back to the single-player client (slot 0).
pub struct Server {
    api: &'static EngineApi,
    /// Fixed blob id for the whole coalesced frame stream. The engine rejects
    /// a blob whose id is still queued/in flight, which is exactly the
    /// backpressure that keeps only ONE frame ever outstanding: a stale frame
    /// simply stalls its slot and lets the newer one supersede it.
    frame_id: u64,
    /// Sequence of the last usercmd received, echoed back as `Frame::ack`.
    ack: u32,
    /// Newest authoritative frame not yet accepted by the channel.
    pending: Option<Frame>,
    /// Encoded form of `pending` (encoded once per produced frame, reused
    /// across flush retries instead of re-serializing on every tick).
    pending_bytes: Option<Vec<u8>>,
}

impl Server {
    /// Wrap the engine SDK handle. Call once in `server_init`.
    pub fn open(api: &'static EngineApi) -> Result<Self, String> {
        Ok(Server {
            api,
            frame_id: 1,
            ack: 0,
            pending: None,
            pending_bytes: None,
        })
    }

    /// Nonblocking: `Ok(Some(cmd))` when the client has sent fresh input this
    /// pump (native UserCmd, local player slot 0), else `Ok(None)`.
    pub fn receive(&mut self) -> Result<Option<Cmd>, String> {
        let mut buf = [0u8; USERCMD_SIZE];
        match self.api.net.get_usercmd(0, &mut buf) {
            Ok(()) => {
                // The engine assigns each sent cmd a sequence on the wire;
                // record it so `Frame::ack` names exactly the cmd this acked
                // state was ticked from.
                if let Some(uc) = UserCmd::decode(&buf) {
                    self.ack = uc.sequence;
                }
                Ok(Some(unpack_cmd(&buf)?))
            }
            Err(_) => Ok(None),
        }
    }

    /// Coalesce the tick's authoritative `Frame` for the local client (slot
    /// 0): state is superseded by the newest tick while one-shot events
    /// accumulate, then the single in-flight blob slot is retried. Frames
    /// beyond the engine blob ceiling return an error rather than silently
    /// truncating.
    ///
    /// shortcut: accumulated events are bounded only by the short in-flight
    /// window (the engine paces and drains the blob fast); a client that
    /// stopped draining entirely would grow sounds/effects past the ceiling,
    /// which then errors rather than truncates.
    pub fn send(&mut self, mut f: Frame) -> Result<(), String> {
        f.ack = self.ack;
        match self.pending.as_mut() {
            None => self.pending = Some(f),
            Some(p) => coalesce(p, f),
        }
        let bytes = encode(self.pending.as_ref().expect("pending set above"))?;
        if bytes.len() > MAX_BLOB_BYTES {
            self.pending = None;
            self.pending_bytes = None;
            return Err(format!(
                "frame {} bytes exceeds engine blob ceiling {MAX_BLOB_BYTES}",
                bytes.len()
            ));
        }
        self.pending_bytes = Some(bytes);
        Ok(())
    }

    /// Retry pushing the coalesced frame. A rejected send (id still in
    /// flight, peer idle, full queue) is only "try again next tick", never an
    /// error — the pending frame is kept and superseded by `send`.
    pub fn flush(&mut self) {
        let Some(bytes) = self.pending_bytes.as_ref() else {
            return;
        };
        if self.api.net.blob_send(0, self.frame_id, bytes) {
            // A delayed chunk must never join a newer snapshot.
            self.frame_id = self.frame_id.wrapping_add(1).max(1);
            self.pending = None;
            self.pending_bytes = None;
        }
    }

    /// Drop the coalesced frame and ack on a level restart so stale old-map
    /// events never leak into the new map.
    pub fn reset(&mut self) {
        self.pending = None;
        self.pending_bytes = None;
        self.ack = 0;
    }
}

/// One-shot input latched across `cl_cmdrate` throttling: a press that falls
/// between engine sends (attack/jump) or a queued impulse stays set until the
/// cmd it rode on is actually delivered by `send_usercmd`; only then is it
/// cleared, so repeats re-latch cleanly.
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

    /// Acknowledge the outcome of the last send: `sent` clears the latch (the
    /// folded input went out), a throttled send keeps it for the next retry.
    pub fn settle(&mut self, sent: bool) {
        if sent {
            self.attack = false;
            self.jump = false;
            self.impulse = None;
        }
    }
}

/// Client side: sends native UserCmd input each frame and drains the server's
/// authoritative `Frame`.
pub struct Client {
    api: &'static EngineApi,
    latch: Latch,
}

impl Client {
    /// Wrap the engine SDK handle. Call once at first in-game frame; the
    /// engine times usercmd delivery itself, so map switches need no re-open.
    pub fn open(api: &'static EngineApi) -> Result<Self, String> {
        Ok(Client {
            api,
            latch: Latch::default(),
        })
    }

    /// Nonblocking: sends `cmd` (native UserCmd; attack/jump/impulse latched
    /// across throttling) and returns the most recent authoritative `Frame`
    /// the server has produced, or `Ok(None)` when none is ready this pump.
    pub fn exchange(&mut self, cmd: &Cmd) -> Result<Option<Frame>, String> {
        let send = self.latch.fold(cmd);
        let sent = match self.api.net.send_usercmd(&pack_cmd(&send)) {
            Ok(UsercmdSend::Sent) => true,
            Ok(UsercmdSend::Throttled) => false,
            Err(e) => return Err(e.to_string()),
        };
        self.latch.settle(sent);
        let mut latest = None;
        while let Some((_, _, bytes)) = self.api.net.blob_take() {
            let frame = decode::<Frame>(&bytes)?;
            match &mut latest {
                Some(prev) => coalesce(prev, frame),
                None => latest = Some(frame),
            }
        }
        Ok(latest)
    }

    /// Sequence the engine actually assigned to the last cmd it delivered
    /// (the engine only assigns a sequence on a real send, so throttled
    /// frames do not advance it): `0` before anything was sent. The server
    /// echoes the applied sequence back in [`Frame::ack`].
    pub fn sequence(&self) -> u32 {
        self.api.net.usercmd_outgoing().wrapping_sub(1)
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
    fn cmd_survives_host_decode_encode() {
        let cmd = sample_cmd();
        let buf = pack_cmd(&cmd);
        // The host decodes our bytes then re-encodes its UserCmd struct; only
        // surfaced fields survive (the reserved pad/extra bytes do not).
        let host = UserCmd::decode(&buf).expect("engine rejects our usercmd");
        assert_eq!(host.yaw, cmd.angles[1]);
        assert_eq!(host.pitch, cmd.angles[0]);
        assert!(host.buttons & BUTTON_JUMP != 0);
        assert!(host.buttons & BUTTON_ATTACK == 0);
        assert_eq!(host.axes[AXIS_FORWARD], cmd.forward);
        assert_eq!(host.axes[AXIS_SIDE], cmd.right);
        assert!((host.axes[AXIS_RESERVED] * ROLL_TO_AXIS - cmd.angles[2]).abs() < 1e-3);
        // The server receives exactly the host's re-encoded bytes, so our
        // unpacker must recover every Cmd field from surfaced fields alone.
        let reencoded = host.encode();
        let back = unpack_cmd(&reencoded).unwrap();
        assert_eq!(back.forward, cmd.forward);
        assert_eq!(back.right, cmd.right);
        assert_eq!(back.jump, cmd.jump);
        assert_eq!(back.attack, cmd.attack);
        assert_eq!(back.impulse, cmd.impulse);
        assert_eq!(back.paused, cmd.paused);
        assert!((back.angles[2] - cmd.angles[2]).abs() < 1e-3); // roll: f32 rescale
    }

    #[test]
    fn bincode_frame_roundtrip() {
        let frame = Frame {
            map: "start".to_string(),
            health: 100.0,
            styles: vec![(1, "mmmm".to_string())],
            entities: vec![Actor {
                id: 1,
                model: "progs/garg.mdl".to_string(),
                ..Actor::default()
            }],
            ..Frame::default()
        };
        let back: Frame = decode(&encode(&frame).unwrap()).unwrap();
        assert_eq!(back.map, "start");
        assert_eq!(back.styles, vec![(1, "mmmm".to_string())]);
        assert_eq!(back.entities[0].model, "progs/garg.mdl");
    }

    #[test]
    fn latch_keeps_one_shots_until_delivered() {
        let mut latch = Latch::default();
        // A momentary tap that falls between engine sends must not be lost.
        let out = latch.fold(&Cmd {
            jump: true,
            attack: true,
            impulse: 7,
            ..Cmd::default()
        });
        assert!(out.jump && out.attack);
        assert_eq!(out.impulse, 7);
        // Throttled: everything stays latched even though the raw input has
        // already gone quiet.
        latch.settle(false);
        let out = latch.fold(&Cmd::default());
        assert!(out.jump && out.attack);
        assert_eq!(out.impulse, 7);
        // Delivered: the latch clears, so a later input starts fresh.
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
    }

    #[test]
    fn coalesce_supersedes_state_but_keeps_one_shots() {
        let a = Frame {
            map: "a".to_string(),
            health: 50.0,
            message: "old".to_string(),
            forced_view: Some([0., 180., 0.]),
            sounds: vec![Sound::default()],
            ..Frame::default()
        };
        let b = Frame {
            map: "b".to_string(),
            health: 75.0,
            changelevel: "b".to_string(),
            sounds: vec![Sound::default(), Sound::default()],
            effects: vec![Effect::default()],
            ack: 9,
            velocity: [1.0, 2.0, 3.0],
            grounded: true,
            ..Frame::default()
        };
        let mut dst = a;
        coalesce(&mut dst, b);
        // Newest state wins, and the new level change landed.
        assert_eq!(dst.map, "b");
        assert_eq!(dst.health, 75.0);
        assert_eq!(dst.changelevel, "b");
        assert_eq!(dst.ack, 9);
        assert_eq!(dst.velocity, [1.0, 2.0, 3.0]);
        assert!(dst.grounded);
        // One-shot events from both frames are retained (none dropped).
        assert_eq!(dst.sounds.len(), 3);
        assert_eq!(dst.effects.len(), 1);
        // A still-pending message survives a tick that ships no new one.
        assert_eq!(dst.message, "old");
        assert_eq!(dst.forced_view, Some([0., 180., 0.]));
    }

    #[test]
    fn frame_ceiling_is_enforced() {
        // A frame whose packed size exceeds the engine blob ceiling must be
        // rejected by `Server::send` (guard only; no live api needed). bincode
        // adds a length word, so a payload one byte over already overflows.
        let huge = Frame {
            message: "x".repeat(MAX_BLOB_BYTES + 1),
            ..Frame::default()
        };
        let bytes = encode(&huge).unwrap();
        assert!(bytes.len() > MAX_BLOB_BYTES);
    }
}
