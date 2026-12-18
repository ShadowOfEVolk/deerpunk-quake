// SPDX-License-Identifier: MPL-2.0
//! Replay unacknowledged native timed UserCmds from the latest authoritative
//! state. The engine stores and sequences every sent cmd
//! (`api.net.usercmd_lookup`); the ack echoed in [`PlayerState::ack`] pairs
//! with the state it arrived on, so the baseline is never mixed across
//! snapshots. `pmove` runs against the brush poses from that same ACK.

use deerpunk_engine_common::network::{UserCmd, USERCMD_RING_SIZE};
use glam::Vec3;

use crate::bsp::Map;
use crate::game::{unpack_cmd, PlayerState};
use crate::physics::{ReplayWorld, VIEW_OFS};
use crate::pmove::PlayerMove;

/// Freeze rather than rewind when the unacknowledged cmd count exceeds the
/// engine's stored ring (a full ring of pending cmds is still valid).
pub(crate) const MAX_PENDING: usize = USERCMD_RING_SIZE;

/// `true` when sequence `a` is strictly after `b` in the u32 command ring.
fn ack_after(a: u32, b: u32) -> bool {
    a != b && a.wrapping_sub(b) < 1 << 31
}

/// Local prediction: replays `(state.ack, outgoing)` through the engine's
/// stored cmds. Reset [`Prediction::default`] whenever the authoritative map
/// changes (the client also does this itself).
#[derive(Default)]
pub struct Prediction {
    /// Ack of the newest snapshot we accepted; older snapshots are stale.
    last_ack: Option<u32>,
    /// Predicted eye of the last accepted frame (freeze fallback).
    last_eye: Option<[f32; 3]>,
    support: Option<(u32, [f32; 3])>,
}

impl Prediction {
    /// Local support model and position on the same timeline as the eye.
    pub fn ground_brush(&self) -> Option<(u32, [f32; 3])> {
        self.support
    }

    /// `state` is the latest authoritative snapshot (its `ack` pairs with its
    /// eye/velocity/grounded); `outgoing` is the engine's next cmd sequence
    /// and `lookup` fetches a stored cmd by sequence.
    pub fn update(
        &mut self,
        map: &Map,
        state: &PlayerState,
        outgoing: u32,
        lookup: impl Fn(u32) -> Option<UserCmd>,
    ) -> [f32; 3] {
        // A snapshot older than the newest we acted on would rewind the
        // baseline; keep the previous prediction instead.
        if let Some(last) = self.last_ack {
            if last != state.ack && !ack_after(state.ack, last) {
                return self.last_eye.unwrap_or(state.eye);
            }
        }
        self.last_ack = Some(state.ack);

        // Dead players and intermissions can't steer; the server drives the
        // view and there is nothing local to predict.
        if state.health <= 0.0 || state.intermission {
            self.support = None;
            self.last_eye = Some(state.eye);
            return state.eye;
        }
        // Lag spike beyond the window (count = cmds in (ack, outgoing); a
        // full ring is valid): freeze rather than replay garbage.
        let count = outgoing.wrapping_sub(state.ack.wrapping_add(1));
        if count > MAX_PENDING as u32 && count < 1 << 31 {
            return self.last_eye.unwrap_or(state.eye);
        }

        let offset = Vec3::Z * VIEW_OFS;
        let mut player = PlayerMove {
            origin: Vec3::from(state.eye) - offset,
            velocity: state.velocity.into(),
            ground: state.grounded.then_some(state.ground_model as usize),
        };
        let mut world = ReplayWorld {
            map,
            brushes: state.brushes,
        };
        let mut seq = state.ack.wrapping_add(1);
        while seq != outgoing {
            match lookup(seq) {
                Some(uc) => {
                    let dt = uc.duration_secs();
                    let input = unpack_cmd(&uc);
                    if dt > 0.0 && !input.paused {
                        world.step(&mut player, &input, dt);
                    }
                }
                // Aged out of the engine's ring: freeze rather than
                // replay a truncated history.
                None => return self.last_eye.unwrap_or(state.eye),
            }
            seq = seq.wrapping_add(1);
        }
        self.support = player.ground.filter(|&id| id != 0).and_then(|id| {
            world
                .brushes
                .iter()
                .find(|b| b.model as usize == id)
                .map(|b| (b.model, b.origin))
        });
        let eye = (player.origin + offset).to_array();
        self.last_eye = Some(eye);
        eye
    }
}
