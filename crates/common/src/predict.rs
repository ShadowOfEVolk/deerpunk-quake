// SPDX-License-Identifier: MPL-2.0
//! Replay unacknowledged input from the latest server state and smooth
//! small corrections. Movement and collision are handled by `physics`.

use std::collections::VecDeque;

use glam::Vec3;

use crate::bsp::Map;
use crate::game::{Cmd, PlayerState};
use crate::physics::{step_player, VIEW_OFS};

/// Freeze rather than discard unacknowledged input when history fills.
pub(crate) const MAX_PENDING: usize = 64;

/// `true` when sequence `a` is strictly after `b` in the u32 command ring.
fn ack_after(a: u32, b: u32) -> bool {
    a != b && a.wrapping_sub(b) < 1 << 31
}

/// Bounded local prediction state; reset [`Prediction::default`] whenever the
/// authoritative map changes (the client also does this itself).
#[derive(Default)]
pub struct Prediction {
    pending: VecDeque<(u32, Cmd, f32)>,
    last_sent: u32,
    last_origin: Option<Vec3>,
    correction: Vec3,
}

impl Prediction {
    pub fn update(
        &mut self,
        map: &Map,
        state: &PlayerState,
        cmd: &Cmd,
        seq: u32,
        dt: f32,
    ) -> [f32; 3] {
        // Throttled render frames belong to the next outgoing command.
        let target = if seq == self.last_sent {
            seq.wrapping_add(1)
        } else {
            seq
        };
        self.last_sent = seq;
        if cmd.paused || state.health <= 0.0 || state.intermission {
            self.pending.clear();
            self.last_origin = None;
            self.correction = Vec3::ZERO;
            return state.eye;
        }
        while self
            .pending
            .front()
            .is_some_and(|(s, _, _)| !ack_after(*s, state.ack))
        {
            self.pending.pop_front();
        }
        let offset = Vec3::Z * VIEW_OFS;
        // Throttled frames can fill history before the sent sequence runs out.
        if self.pending.len() == MAX_PENDING
            || (ack_after(seq, state.ack) && seq.wrapping_sub(state.ack) >= MAX_PENDING as u32)
        {
            return self.last_origin.map_or(state.eye, |last| {
                (last + offset + self.correction).to_array()
            });
        }
        let mut origin = Vec3::from(state.eye) - offset;
        let mut velocity = Vec3::from(state.velocity);
        let mut grounded = state.grounded;
        for (_, input, elapsed) in &self.pending {
            step_player(
                map,
                &mut origin,
                &mut velocity,
                &mut grounded,
                input,
                *elapsed,
            );
        }

        // Smooth only the server correction, never the current input or a teleport.
        if let Some(last) = self.last_origin {
            let error = last + self.correction - origin;
            self.correction = if dt > 0.0 && error.length_squared() < 24.0 * 24.0 {
                error * (-30.0 * dt).exp()
            } else {
                Vec3::ZERO
            };
        }
        if dt > 0.0 && ack_after(target, state.ack) {
            let elapsed = dt.min(0.1);
            self.pending.push_back((target, cmd.clone(), elapsed));
            step_player(map, &mut origin, &mut velocity, &mut grounded, cmd, elapsed);
        }
        self.last_origin = Some(origin);
        (origin + offset + self.correction).to_array()
    }
}
