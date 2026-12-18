// SPDX-License-Identifier: GPL-2.0-or-later

//! Shared player movement, one `pmove` for the authoritative server and the
//! predicted client: a faithful port of id Software's `SV_ClientThink` /
//! `SV_AirMove` / `SV_WalkMove` / `SV_FlyMove` / `SV_TryUnstick` /
//! `SV_WallFriction` / `SV_ClipVelocity`.
//!
//! The world/entity layer is abstracted behind [`MoveContext`]: the server
//! wires it to the BSP map + entity table (hull sweeps, relinks, touch
//! impacts), the predictor to static geometry and nearby ACK brush hulls.
//!
//! Water steering is *not* here: the server keeps `SV_WaterMove` and calls
//! [`walk_move`] standalone with the post-input velocity
//! (`allow_air_step = true` in water). Non-player flying movers reuse
//! [`fly_move`] directly.

use glam::Vec3;

use crate::game::Cmd;
use crate::physics::{wall_friction_velocity, Trace};

// ---------------------------------------------------------------------------
// constants (id1 sv_user.c / servercfg)
// ---------------------------------------------------------------------------

/// Scales the normalized -1..1 cmd axes to Quake's wish speed (`sv_maxspeed`).
const MOVE_SCALE: f32 = 320.0;
/// `sv_maxspeed`; the wish is capped to it before use.
const MAX_SPEED: f32 = 320.0;
/// `SV_FRICTION` (ground).
const FRICTION: f32 = 4.0;
/// `SV_EDGEFRICTION` multiplier when the leading edge runs over a dropoff.
const EDGE_FRICTION: f32 = 2.0;
/// `SV_STOPSPEED`: friction control floor.
const STOP_SPEED: f32 = 100.0;
/// `SV_ACCELERATE`.
const ACCELERATE: f32 = 10.0;
/// `SV_AirAccelerate` wish-speed cap.
const AIR_CAP: f32 = 30.0;
/// `SV_MAXVELOCITY` per-axis clamp (`SV_CheckVelocity`).
const MAX_VELOCITY: f32 = 2000.0;
/// Vertical speed of a jump, units/s (id1 `client.qc` value).
const JUMP_VELOCITY: f32 = 270.0;
/// `STEPSIZE`: how high a stair the player can climb.
const STEP_SIZE: f32 = 18.0;
/// `STOP_EPSILON` in `clip_velocity`.
const STOP_EPSILON: f32 = 0.1;
/// `MAX_CLIP_PLANES` in `SV_FlyMove`.
const MAX_CLIP_PLANES: usize = 5;

/// Ground-edge friction probe: forward reach from the origin.
const EDGE_FORWARD: f32 = 16.0;
/// Ground-edge probe start height: the player's feet (`mins.z`).
const EDGE_FEET_Z: f32 = -24.0;
/// Ground-edge probe drop depth.
const EDGE_DROP: f32 = 34.0;

// ---------------------------------------------------------------------------
// state + context
// ---------------------------------------------------------------------------

/// Mutable player movement state for one `pmove` step.
///
/// `ground` is `Some(0)` standing on the world, `Some(id)` on BSP entity
/// `id`, `None` airborne (SV `FL_ONGROUND` + `groundentity`).
#[derive(Clone, Debug, Default)]
pub struct PlayerMove {
    pub origin: Vec3,
    pub velocity: Vec3,
    pub ground: Option<usize>,
}

/// Collision queries and contact handling for the current mover's hull.
pub trait MoveContext {
    /// `SV_Move` from `start` to `end` (the mover's hull is context state).
    fn trace(&self, start: Vec3, end: Vec3) -> Trace;
    /// Point-size sweep for the ground-edge friction probe (zero hull).
    fn edge_trace(&self, start: Vec3, end: Vec3) -> Trace;
    /// Whether landing on `entity` puts the player on the ground
    /// (SV: `entity == 0 || solid == SOLID_BSP`).
    fn can_stand(&self, entity: usize) -> bool;
    /// Collision side effects after a sweep: relink/touch-impact bookkeeping.
    /// Receives the trace after a sweep hit a non-world entity, and for every
    /// `push_entity` move (world or free included) that must relink
    /// (`relink = true`: step up/down and unstick). Not called on simple
    /// flying motion except entity impacts.
    fn contact(&mut self, trace: &Trace, relink: bool);
}

// ---------------------------------------------------------------------------
// public entry points
// ---------------------------------------------------------------------------

/// One player movement tick: velocity clamp, jump, gravity, steering and
/// friction, then the bump-slide walk. `gravity` is absolute units/s²
/// (800 normal).
pub fn pmove(
    ctx: &mut impl MoveContext,
    player: &mut PlayerMove,
    cmd: &Cmd,
    dt: f32,
    gravity: f32,
) {
    // SV_CheckVelocity: NaN -> 0 and per-axis clamp.
    if !player.velocity.is_finite() {
        player.velocity = Vec3::ZERO;
    }
    player.velocity = player
        .velocity
        .clamp(-Vec3::splat(MAX_VELOCITY), Vec3::splat(MAX_VELOCITY));

    // QC PlayerPreThink jump impulse lands before SV_AddGravity.
    if cmd.jump && player.ground.is_some() {
        player.velocity.z = JUMP_VELOCITY;
        player.ground = None;
    }
    player.velocity.z -= gravity * dt;

    // SV_AirMove steering + SV_UserFriction / SV_Accelerate / air control.
    let yaw = cmd.angles[1];
    let (sy, cy) = yaw.to_radians().sin_cos();
    let forward = Vec3::new(cy, sy, 0.0);
    let right = Vec3::new(sy, -cy, 0.0);
    let mut wishvel = forward * (cmd.forward * MOVE_SCALE) + right * (cmd.right * MOVE_SCALE);
    let mut wishspeed = wishvel.length();
    if wishspeed > MAX_SPEED {
        wishvel *= MAX_SPEED / wishspeed;
        wishspeed = MAX_SPEED;
    }

    if player.ground.is_some() {
        // SV_UserFriction; extra friction when the leading edge runs over a
        // dropoff (probe: 16 forward at the feet, 34 down).
        let vel = player.velocity;
        let horiz = Vec3::new(vel.x, vel.y, 0.0);
        let speed = horiz.length();
        if speed > 0.0 {
            let dir = horiz / speed;
            let start = Vec3::new(
                player.origin.x + dir.x * EDGE_FORWARD,
                player.origin.y + dir.y * EDGE_FORWARD,
                player.origin.z + EDGE_FEET_Z,
            );
            let stop = start - Vec3::new(0.0, 0.0, EDGE_DROP);
            let tr = ctx.edge_trace(start, stop);
            let friction = if tr.fraction == 1.0 {
                FRICTION * EDGE_FRICTION
            } else {
                FRICTION
            };
            let control = speed.max(STOP_SPEED);
            let newspeed = (speed - dt * control * friction).max(0.0);
            let k = newspeed / speed;
            player.velocity = Vec3::new(vel.x * k, vel.y * k, vel.z);
        }
        // SV_Accelerate.
        let dir = if wishspeed > 0.0 {
            wishvel.normalize_or_zero()
        } else {
            Vec3::ZERO
        };
        let addspeed = wishspeed - player.velocity.dot(dir);
        if addspeed > 0.0 {
            let accel = (ACCELERATE * dt * wishspeed).min(addspeed);
            player.velocity += dir * accel;
        }
    } else {
        // SV_AirAccelerate: only a fraction of the wish speed applies.
        let wishspd = wishspeed.min(AIR_CAP);
        let dir = if wishspeed > 0.0 {
            wishvel.normalize_or_zero()
        } else {
            Vec3::ZERO
        };
        let addspeed = wishspd - player.velocity.dot(dir);
        if addspeed > 0.0 {
            let accel = (ACCELERATE * wishspd * dt).min(addspeed);
            player.velocity += dir * accel;
        }
    }

    walk_move(ctx, player, dt, yaw, false);
}

/// `SV_WalkMove`: bump-slide, then try stepping up an 18-unit stair.
///
/// Standalone entry so the server's water path can reuse it with the
/// post-input velocity; `allow_air_step` replaces the waterlevel check
/// (SV: stair-up only while grounded or in water). `yaw` is the view yaw in
/// degrees, feeding `SV_WallFriction`.
pub fn walk_move(
    ctx: &mut impl MoveContext,
    player: &mut PlayerMove,
    dt: f32,
    yaw: f32,
    allow_air_step: bool,
) {
    let oldonground = player.ground.is_some();
    player.ground = None;
    let oldorg = player.origin;
    let oldvel = player.velocity;

    let mut steptrace = None;
    let clip = fly_move(ctx, player, dt, &mut steptrace);
    if clip & 2 == 0 {
        return; // moved fine, no wall/step hit
    }
    if !oldonground && !allow_air_step {
        return; // don't stair up while airborne
    }

    let nosteporg = player.origin;
    let nostepvel = player.velocity;
    let nostepground = player.ground;

    // Try moving up and forward to go up a step.
    player.origin = oldorg;
    push(ctx, player, Vec3::new(0.0, 0.0, STEP_SIZE));
    player.velocity = Vec3::new(oldvel.x, oldvel.y, 0.0);
    let mut clip = fly_move(ctx, player, dt, &mut steptrace);
    if clip != 0 {
        let o = player.origin;
        if (oldorg.x - o.x).abs() < 0.03125 && (oldorg.y - o.y).abs() < 0.03125 {
            clip = try_unstick(ctx, player, oldvel);
        }
    }
    if clip & 2 != 0 {
        if let Some(st) = steptrace.as_ref() {
            wall_friction(player, st, yaw);
        }
    }

    // Move down onto the step; landing sets ground, otherwise revert.
    let downtrace = push(ctx, player, Vec3::new(0.0, 0.0, -STEP_SIZE + oldvel.z * dt));
    if downtrace.normal.z > 0.7 && ctx.can_stand(downtrace.entity) {
        player.ground = Some(downtrace.entity);
    } else {
        player.origin = nosteporg;
        player.velocity = nostepvel;
        player.ground = nostepground;
    }
}

/// `SV_FlyMove`: bump-slide along the velocity for `dt`. Returns blocked bits
/// (1 = floor, 2 = wall/step; 3/7 = dead stop). The last wall trace lands in
/// `steptrace` for `SV_WallFriction`. Also usable for non-player flying.
pub fn fly_move(
    ctx: &mut impl MoveContext,
    player: &mut PlayerMove,
    dt: f32,
    steptrace: &mut Option<Trace>,
) -> u8 {
    let primal = player.velocity;
    let mut original = primal;
    let mut velocity = primal;
    let mut numplanes = 0usize;
    let mut planes = [Vec3::ZERO; MAX_CLIP_PLANES];
    let mut blocked: u8 = 0;
    let mut time_left = dt;

    for _bump in 0..4 {
        if velocity == Vec3::ZERO {
            break;
        }
        let end = player.origin + time_left * velocity;
        let mut trace = ctx.trace(player.origin, end);

        if trace.allsolid {
            // trapped in solid
            player.velocity = Vec3::ZERO;
            return 3;
        }

        if trace.fraction > 0.0 {
            // covered some distance
            player.origin = trace.end;
            original = velocity;
            numplanes = 0;
        }

        if trace.fraction == 1.0 {
            break; // moved the entire distance
        }

        // World hits (entity 0) still count as floor/wall for blocked bits.
        if trace.normal.z > 0.7 {
            blocked |= 1; // floor
            if ctx.can_stand(trace.entity) {
                player.ground = Some(trace.entity);
            }
        }
        if trace.normal.z == 0.0 {
            blocked |= 2; // step/wall
            *steptrace = Some(trace);
        }

        if trace.entity != 0 {
            ctx.contact(&trace, false);
        }

        time_left -= time_left * trace.fraction;

        if numplanes >= MAX_CLIP_PLANES {
            player.velocity = Vec3::ZERO;
            return 3;
        }

        planes[numplanes] = trace.normal;
        numplanes += 1;

        // modify original velocity so it parallels all of the clip planes
        let mut i = 0usize;
        loop {
            let (nv, _) = clip_velocity(original, planes[i], 1.0);
            let mut j = 0usize;
            while j < numplanes {
                if j != i && nv.dot(planes[j]) < 0.0 {
                    break;
                }
                j += 1;
            }
            if j == numplanes {
                velocity = nv;
                break;
            }
            i += 1;
            if i >= numplanes {
                // go along the crease of two planes
                if numplanes != 2 {
                    player.velocity = Vec3::ZERO;
                    return 7;
                }
                let dir = planes[0].cross(planes[1]);
                velocity = dir * dir.dot(original);
                break;
            }
        }
        player.velocity = velocity;

        // if the new velocity is against the primal velocity, stop dead
        if velocity.dot(primal) <= 0.0 {
            player.velocity = Vec3::ZERO;
            return blocked;
        }
    }

    player.velocity = velocity;
    blocked
}

/// `SV_ClipVelocity`; blocked bits: 1 = floor (normal.z > 0), 2 = step/wall
/// (normal.z == 0).
pub fn clip_velocity(in_v: Vec3, normal: Vec3, overbounce: f32) -> (Vec3, u8) {
    let mut blocked: u8 = 0;
    if normal.z > 0.0 {
        blocked |= 1;
    }
    if normal.z == 0.0 {
        blocked |= 2;
    }
    let backoff = in_v.dot(normal) * overbounce;
    let mut out = Vec3::ZERO;
    for i in 0..3 {
        let change = normal[i] * backoff;
        let mut o = in_v[i] - change;
        if o > -STOP_EPSILON && o < STOP_EPSILON {
            o = 0.0;
        }
        out[i] = o;
    }
    (out, blocked)
}

// ---------------------------------------------------------------------------
// internals
// ---------------------------------------------------------------------------

/// `SV_PushEntity`: sweep by `push`, land at `trace.end`, relink/touch via
/// [`MoveContext::contact`]. Used by step up/down and unstick.
fn push(ctx: &mut impl MoveContext, player: &mut PlayerMove, push: Vec3) -> Trace {
    let trace = ctx.trace(player.origin, player.origin + push);
    player.origin = trace.end;
    ctx.contact(&trace, true);
    trace
}

/// `SV_WallFriction` (sv_user.c): shave the tangential velocity against a
/// stepped wall using the player's forward view yaw.
fn wall_friction(player: &mut PlayerMove, step: &Trace, yaw: f32) {
    if let Some(v) = wall_friction_velocity(player.velocity, step.normal, yaw) {
        player.velocity = v;
    }
}

/// `SV_TryUnstick`: shove the entity in 8 directions; first successful shove
/// wins.
fn try_unstick(ctx: &mut impl MoveContext, player: &mut PlayerMove, oldvel: Vec3) -> u8 {
    let oldorg = player.origin;
    const DIRS: [(f32, f32); 8] = [
        (2.0, 0.0),
        (0.0, 2.0),
        (-2.0, 0.0),
        (0.0, -2.0),
        (2.0, 2.0),
        (-2.0, 2.0),
        (2.0, -2.0),
        (-2.0, -2.0),
    ];
    for (dx, dy) in DIRS {
        push(ctx, player, Vec3::new(dx, dy, 0.0));
        player.velocity = Vec3::new(oldvel.x, oldvel.y, 0.0);
        let mut none = None;
        let clip = fly_move(ctx, player, 0.1, &mut none);
        let o = player.origin;
        if (oldorg.x - o.x).abs() > 4.0 || (oldorg.y - o.y).abs() > 4.0 {
            return clip;
        }
        player.origin = oldorg;
    }
    player.velocity = Vec3::ZERO;
    7
}
