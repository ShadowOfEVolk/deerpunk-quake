//! Bounded local input prediction with ack-based reconciliation.
//!
//! Every client frame the client calls [`Prediction::update`] with the latest
//! authoritative [`PlayerState`] and the `Cmd` it is sending (plus the
//! client's own command sequence, the value the server echoes back as
//! `PlayerState::ack`). The
//! predictor keeps the commands the server has not acknowledged yet
//! (`seq > state.ack`) in a bounded buffer, re-derives the predicted state
//! from the last authoritative snapshot plus that tail, and returns the
//! predicted eye position — so input responds with zero round trip.
//!
//!
//! The movement model mirrors the server's player step (input steering,
//! ground friction / acceleration, air control, gravity, jump, bump-slide and
//! stair step) against the *world hulls only*. Water, entity movers, monsters
//! and QuakeC side effects are not simulated locally; the ack-based resync
//! bounds the error to the frames in flight.
//!
//! This module also hosts the shared server/client swept-box collision: the
//! world-hull sweep the server exposes as `SV_Move`'s world branch. The
//! server's entity layer (`TraceWorld`, the `SOLID_*` types) lives in
//! `qc::motion::bsp`, which drains these primitives through [`move_world`],
//! [`hull_trace`] and [`box_trace`].

use std::collections::VecDeque;

use glam::Vec3;

use crate::bsp::{ClipNode, Map, Plane, CONTENTS_SOLID};
use crate::game::{Cmd, PlayerState};

// ---------------------------------------------------------------------------
// shared BSP swept-box collision (world)
// ---------------------------------------------------------------------------

/// Backs trace endpoints off a plane so an impact never sits *inside* solid.
const DIST_EPSILON: f32 = 0.03125;

/// Clip box for each hull: `[mins, maxs]`, index bodyless rows by hull number.
pub const HULL_CLIP: [[[f32; 3]; 2]; 3] = [
    [[0.0; 3], [0.0; 3]],
    [[-16.0, -16.0, -24.0], [16.0, 16.0, 32.0]],
    [[-32.0, -32.0, -24.0], [32.0, 32.0, 64.0]],
];

/// Result of a hull sweep; `fraction` 1.0 = no hit, `end` the swept endpoint.
#[derive(Debug, Clone, Copy)]
pub struct Trace {
    /// 1.0 = no hit.
    pub fraction: f32,
    pub end: Vec3,
    /// Zero unless hit.
    pub normal: Vec3,
    /// 0 = world; the server's entity sweeps set it to the hit entity id.
    pub entity: usize,
    pub startsolid: bool,
    pub allsolid: bool,
    pub inwater: bool,
    pub inopen: bool,
}

/// `fraction` / `endpos` / contents flags accumulated down the recursion.
struct State {
    fraction: f32,
    endpoint: Vec3,
    normal: Vec3,
    startsolid: bool,
    allsolid: bool,
    inopen: bool,
    inwater: bool,
}

impl State {
    fn new(end: Vec3) -> Self {
        Self {
            fraction: 1.0,
            endpoint: end,
            normal: Vec3::ZERO,
            startsolid: false,
            // Set false as soon as any non-solid leaf is entered.
            allsolid: true,
            inopen: false,
            inwater: false,
        }
    }
}

pub fn free_trace(end: Vec3) -> Trace {
    Trace {
        fraction: 1.0,
        end,
        normal: Vec3::ZERO,
        entity: 0,
        startsolid: false,
        allsolid: false,
        inwater: false,
        inopen: true,
    }
}

/// Signed plane distance; axis-aligned planes take the exact fast path.
fn plane_dist(p: &Plane, v: Vec3) -> f32 {
    let n = p.normal;
    let axis = if n[0].abs() == 1.0 && n[1] == 0.0 && n[2] == 0.0 {
        Some(0)
    } else if n[1].abs() == 1.0 && n[0] == 0.0 && n[2] == 0.0 {
        Some(1)
    } else if n[2].abs() == 1.0 && n[0] == 0.0 && n[1] == 0.0 {
        Some(2)
    } else {
        None
    };
    match axis {
        Some(a) => v[a] - p.dist,
        None => Vec3::from(n).dot(v) - p.dist,
    }
}

/// Contents of a point within a hull, following clipnode children down to a
/// negative contents leaf. Out-of-range nodes read as solid (conservative).
fn point_contents(planes: &[Plane], clipnodes: &[ClipNode], mut num: i32, p: Vec3) -> i32 {
    while num >= 0 {
        let Some(node) = clipnodes.get(num as usize) else {
            return CONTENTS_SOLID;
        };
        let Some(plane) = planes.get(node.plane) else {
            return CONTENTS_SOLID;
        };
        num = node.children[if plane_dist(plane, p) < 0.0 { 1 } else { 0 }];
    }
    num
}

/// Trace a segment `p1 -> p2` through a hull, recursing the clipnode tree.
/// Returns `false` on a hit (filling `st`), `true` when the whole segment is
/// free space. `root` is the hull headnode used by the impact-backup loop.
#[allow(clippy::too_many_arguments)]
fn hull_check(
    planes: &[Plane],
    clipnodes: &[ClipNode],
    root: i32,
    num: i32,
    p1f: f32,
    p2f: f32,
    p1: Vec3,
    p2: Vec3,
    st: &mut State,
) -> bool {
    if num < 0 {
        if num != CONTENTS_SOLID {
            st.allsolid = false;
            if num == crate::bsp::CONTENTS_EMPTY {
                st.inopen = true;
            } else {
                st.inwater = true;
            }
        } else {
            st.startsolid = true;
        }
        return true;
    }
    // Bounds guard: unknown nodes are treated as free passage rather than panic.
    let Some(node) = clipnodes.get(num as usize) else {
        return true;
    };
    let Some(plane) = planes.get(node.plane) else {
        return true;
    };

    let t1 = plane_dist(plane, p1);
    let t2 = plane_dist(plane, p2);
    if t1 >= 0.0 && t2 >= 0.0 {
        return hull_check(
            planes,
            clipnodes,
            root,
            node.children[0],
            p1f,
            p2f,
            p1,
            p2,
            st,
        );
    }
    if t1 < 0.0 && t2 < 0.0 {
        return hull_check(
            planes,
            clipnodes,
            root,
            node.children[1],
            p1f,
            p2f,
            p1,
            p2,
            st,
        );
    }

    // Crossing the split plane.
    let frac = (if t1 < 0.0 {
        (t1 + DIST_EPSILON) / (t1 - t2)
    } else {
        (t1 - DIST_EPSILON) / (t1 - t2)
    })
    .clamp(0.0, 1.0);
    let midf = p1f + (p2f - p1f) * frac;
    let mid = p1 + (p2 - p1) * frac;
    let side = t1 < 0.0; // true -> p1 is behind the plane
    let child = node.children[side as usize];

    if !hull_check(planes, clipnodes, root, child, p1f, midf, p1, mid, st) {
        return false;
    }

    // If the far side at the crossing point is not solid, keep going through.
    if point_contents(planes, clipnodes, node.children[side as usize ^ 1], mid) != CONTENTS_SOLID {
        return hull_check(
            planes,
            clipnodes,
            root,
            node.children[side as usize ^ 1],
            midf,
            p2f,
            mid,
            p2,
            st,
        );
    }

    // Impact on this plane.
    if st.allsolid {
        return false; // never got out of solid
    }
    st.normal = if side {
        -Vec3::from(plane.normal)
    } else {
        Vec3::from(plane.normal)
    };

    // Back the impact point off until it is not inside solid.
    let mut frac = frac;
    let mut midf = midf;
    let mut mid = mid;
    loop {
        if point_contents(planes, clipnodes, root, mid) != CONTENTS_SOLID {
            break;
        }
        frac -= 0.1;
        if frac < 0.0 {
            st.fraction = midf;
            st.endpoint = mid;
            return false;
        }
        midf = p1f + (p2f - p1f) * frac;
        mid = p1 + (p2 - p1) * frac;
    }
    st.fraction = midf;
    st.endpoint = mid;
    false
}

/// Trace a `start -> end` sweep against a hull, applying the box offset.
#[allow(clippy::too_many_arguments)]
fn clip_to_hull(
    planes: &[Plane],
    clipnodes: &[ClipNode],
    root: i32,
    offset: Vec3,
    start: Vec3,
    end: Vec3,
    backup_root: i32,
    entity: usize,
) -> Trace {
    let mut st = State::new(end);
    hull_check(
        planes,
        clipnodes,
        backup_root,
        root,
        0.0,
        1.0,
        start - offset,
        end - offset,
        &mut st,
    );
    let hit = st.fraction < 1.0 || st.startsolid;
    let end = if st.fraction != 1.0 {
        st.endpoint + offset
    } else {
        end
    };
    Trace {
        fraction: st.fraction,
        end,
        normal: st.normal,
        entity: if hit { entity } else { 0 },
        startsolid: st.startsolid,
        allsolid: st.allsolid,
        inwater: st.inwater,
        inopen: st.inopen,
    }
}

/// Trace a segment against an AABB (`bmin`..`bmax`) expressed as a 6-node box
/// hull ladder (`SV_InitBoxHull`). The box interior is solid; outside is empty.
/// `bmin`/`bmax` must already carry the mover-size expansion from the caller.
fn box_hull_check(bmin: Vec3, bmax: Vec3, start: Vec3, end: Vec3, st: &mut State) -> bool {
    let mut planes = [const {
        Plane {
            normal: [0.0; 3],
            dist: 0.0,
        }
    }; 6];
    let mut nodes = [const {
        ClipNode {
            plane: 0,
            children: [0; 2],
        }
    }; 6];
    for i in 0..6 {
        let axis = i >> 1;
        let mut normal = [0.0; 3];
        normal[axis] = 1.0;
        let dist = if i & 1 == 0 { bmax[axis] } else { bmin[axis] };
        planes[i] = Plane { normal, dist };
        let side = i & 1;
        let mut ch = [0i32; 2];
        ch[side] = crate::bsp::CONTENTS_EMPTY;
        ch[side ^ 1] = if i != 5 {
            (i + 1) as i32
        } else {
            CONTENTS_SOLID
        };
        nodes[i] = ClipNode {
            plane: i,
            children: ch,
        };
    }
    hull_check(&planes, &nodes, 0, 0, 0.0, 1.0, start, end, st)
}

/// `SV_Move` world branch: sweep a box `start -> end` against the world hulls
/// (model 0), picking the hull from the mover size with the hull-0 fallback,
/// exactly like the server's `sv_move`. No entity clipping.
pub fn move_world(map: &Map, start: Vec3, mins: Vec3, maxs: Vec3, end: Vec3) -> Trace {
    let Some(empty_map) = map.models.first() else {
        return free_trace(end);
    };
    let sz = maxs - mins;
    let mut h = if sz.x < 3.0 {
        0
    } else if sz.x <= 32.0 {
        1
    } else {
        2
    };
    let mut root = empty_map.headnodes[h];
    if root < 0 {
        h = 0;
        root = empty_map.headnodes[0];
    }
    if root < 0 {
        return free_trace(end);
    }
    let offset = Vec3::from(HULL_CLIP[h][0]) - mins; // world origin 0
    clip_to_hull(
        &map.planes,
        &map.clipnodes,
        root,
        offset,
        start,
        end,
        root,
        0,
    )
}

/// Sweep a box against a SOLID_BSP brush entity's hull, in the server.
/// `offset` places the sweep in the entity's origin space, `entity` is
/// reported on hit, `backup_root` is used by the impact-backup loop.
#[allow(clippy::too_many_arguments)]
pub fn hull_trace(
    planes: &[Plane],
    clipnodes: &[ClipNode],
    root: i32,
    offset: Vec3,
    start: Vec3,
    end: Vec3,
    backup_root: i32,
    entity: usize,
) -> Trace {
    clip_to_hull(
        planes,
        clipnodes,
        root,
        offset,
        start,
        end,
        backup_root,
        entity,
    )
}

/// Sweep a box against a SOLID_BBOX / SOLID_SLIDEBOX entity: the entity's
/// AABB (`hullmins`..`hullmaxs`, already expanded by the mover size) as a
/// 6-node ladder, offset to the entity origin. `entity` is reported on hit.
pub fn box_trace(
    hullmins: Vec3,
    hullmaxs: Vec3,
    start: Vec3,
    end: Vec3,
    offset: Vec3,
    entity: usize,
) -> Trace {
    let mut st = State::new(end - offset);
    box_hull_check(hullmins, hullmaxs, start - offset, end - offset, &mut st);
    let hit = st.fraction < 1.0 || st.startsolid;
    let end = if st.fraction != 1.0 {
        st.endpoint + offset
    } else {
        end
    };
    Trace {
        fraction: st.fraction,
        end,
        normal: st.normal,
        entity: if hit { entity } else { 0 },
        startsolid: st.startsolid,
        allsolid: st.allsolid,
        inwater: st.inwater,
        inopen: st.inopen,
    }
}

// ---------------------------------------------------------------------------
// bounded local player prediction
// ---------------------------------------------------------------------------

/// Scales the normalized -1..1 cmd axes to Quake's wish speed (`sv_maxspeed`).
const MOVE_SCALE: f32 = 320.0;
/// `sv_maxspeed`; forward/right wishes are capped to it before use.
const MAX_SPEED: f32 = 320.0;
/// `SV_GRAVITY`.
const FALL_SPEED: f32 = 800.0;
/// `SV_FRICTION` (ground).
const FRICTION: f32 = 4.0;
/// `SV_STOPSPEED`: friction control floor.
const STOP_SPEED: f32 = 100.0;
/// `SV_ACCELERATE`.
const ACCELERATE: f32 = 10.0;
/// `SV_AirAccelerate` wish-speed cap.
const AIR_CAP: f32 = 30.0;
/// `SV_MAXVELOCITY` per-axis clamp.
const MAX_VELOCITY: f32 = 2000.0;
/// Vertical speed of a jump, units/s (id1 `client.qc` value).
const JUMP_VELOCITY: f32 = 270.0;
/// `STEPSIZE`: how high a stair the player can climb.
const STEP_SIZE: f32 = 18.0;
/// `STOP_EPSILON` in `clip_velocity`.
const STOP_EPSILON: f32 = 0.1;
/// `MAX_CLIP_PLANES` in `SV_FlyMove`.
const MAX_CLIP_PLANES: usize = 5;
/// Player hull (Quake `hull 1`), from [`HULL_CLIP`].
const HULL_MINS: Vec3 = Vec3::new(-16.0, -16.0, -24.0);
const HULL_MAXS: Vec3 = Vec3::new(16.0, 16.0, 32.0);
/// Standing eye height above the feet (QC `view_ofs.z`); prediction stores
/// feet and reports the eye. `shortcut: a ducked player's view_ofs differs`,
/// but the Cmd contract carries no duck state.
const VIEW_OFS: f32 = 22.0;
/// Pending command tail cap. Only un-acked commands are retained, so this
/// only fills when the client is starved; reprocessing stays O(cap).
const MAX_PENDING: usize = 64;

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
            if self.pending.len() == MAX_PENDING {
                self.pending.pop_front();
            }
            let elapsed = dt.min(0.1);
            self.pending.push_back((target, cmd.clone(), elapsed));
            step_player(map, &mut origin, &mut velocity, &mut grounded, cmd, elapsed);
        }
        self.last_origin = Some(origin);
        (origin + offset + self.correction).to_array()
    }
}

/// One server-style player step (world-only) for `dt` seconds, mirroring
/// `qc::motion`'s `player_physics` + `player_input` + `walk_move`.
fn step_player(
    map: &Map,
    origin: &mut Vec3,
    velocity: &mut Vec3,
    grounded: &mut bool,
    cmd: &Cmd,
    dt: f32,
) {
    // SV_CheckVelocity: NaN -> 0 and per-axis clamp.
    let mut v = *velocity;
    if !v.is_finite() {
        v = Vec3::ZERO;
    }
    v = v.clamp(-Vec3::splat(MAX_VELOCITY), Vec3::splat(MAX_VELOCITY));

    // SV_AddGravity (entity gravity 1.0; no water modelled).
    v.z -= FALL_SPEED * dt;

    // Jump (the QC clears FL_ONGROUND before this code in the server, so the
    // jump tick uses air control; mirrored by clearing here).
    if cmd.jump && *grounded {
        v.z = JUMP_VELOCITY;
        *grounded = false;
    }

    // SV_AirMove steering: wish velocity from the yaw/axes.
    let yaw = cmd.angles[1].to_radians();
    let (sy, cy) = yaw.sin_cos();
    let forward = Vec3::new(cy, sy, 0.0);
    let right = Vec3::new(sy, -cy, 0.0);
    let mut wishvel = forward * (cmd.forward * MOVE_SCALE) + right * (cmd.right * MOVE_SCALE);
    let mut wishspeed = wishvel.length();
    if wishspeed > MAX_SPEED {
        wishvel *= MAX_SPEED / wishspeed;
        wishspeed = MAX_SPEED;
    }

    if *grounded {
        // SV_UserFriction (`shortcut: the 16-unit edge-dropoff probe is
        // skipped, so running off a ledge keeps slightly more speed`).
        let horiz = Vec3::new(v.x, v.y, 0.0);
        let speed = horiz.length();
        if speed > 0.0 {
            let control = speed.max(STOP_SPEED);
            let newspeed = (speed - dt * control * FRICTION).max(0.0);
            let k = newspeed / speed;
            v.x *= k;
            v.y *= k;
        }
        // SV_Accelerate.
        let dir = if wishspeed > 0.0 {
            wishvel.normalize_or_zero()
        } else {
            Vec3::ZERO
        };
        let addspeed = wishspeed - v.dot(dir);
        if addspeed > 0.0 {
            let accel = (ACCELERATE * dt * wishspeed).min(addspeed);
            v += dir * accel;
        }
    } else {
        // SV_AirAccelerate: only a fraction of the wish speed applies.
        let wishspd = wishspeed.min(AIR_CAP);
        let dir = if wishspeed > 0.0 {
            wishvel.normalize_or_zero()
        } else {
            Vec3::ZERO
        };
        let addspeed = wishspd - v.dot(dir);
        if addspeed > 0.0 {
            let accel = (ACCELERATE * wishspd * dt).min(addspeed);
            v += dir * accel;
        }
    }
    *velocity = v;

    walk_move(map, origin, velocity, grounded, dt);
}

/// SV_WalkMove: bump-slide, then try stepping up an 18-unit stair.
fn walk_move(map: &Map, origin: &mut Vec3, velocity: &mut Vec3, grounded: &mut bool, dt: f32) {
    let oldonground = *grounded;
    *grounded = false;
    let oldorg = *origin;
    let oldvel = *velocity;

    let mut steptrace = None;
    let clip = fly_move(map, origin, velocity, grounded, dt, &mut steptrace);
    if clip & 2 == 0 {
        return; // moved fine, no wall/step hit
    }
    if !oldonground {
        return; // don't stair up while airborne (server: ... && waterlevel == 0)
    }

    let nosteporg = *origin;
    let nostepvel = *velocity;

    // Try moving up and forward to go up a step.
    *origin = oldorg;
    let up = *origin + Vec3::new(0.0, 0.0, STEP_SIZE);
    *origin = move_world(map, *origin, HULL_MINS, HULL_MAXS, up).end;
    *velocity = Vec3::new(oldvel.x, oldvel.y, 0.0);
    let _ = fly_move(map, origin, velocity, grounded, dt, &mut steptrace);
    // (server applies SV_WallFriction here; approximated away)

    // Move down onto the step; landing sets grounded, otherwise revert.
    let down = *origin - Vec3::new(0.0, 0.0, STEP_SIZE - oldvel.z * dt);
    let down_trace = move_world(map, *origin, HULL_MINS, HULL_MAXS, down);
    if down_trace.normal.z > 0.7 {
        *origin = down_trace.end;
        *grounded = true;
    } else {
        *origin = nosteporg;
        *velocity = nostepvel;
    }
}

/// SV_FlyMove against the world only. Returns blocked bits
/// (1 = floor, 2 = wall/step; 3/7 = dead stop).
fn fly_move(
    map: &Map,
    origin: &mut Vec3,
    velocity: &mut Vec3,
    grounded: &mut bool,
    dt: f32,
    steptrace: &mut Option<Trace>,
) -> u8 {
    let primal = *velocity;
    let mut original = primal;
    let mut vel = primal;
    let mut numplanes = 0usize;
    let mut planes = [Vec3::ZERO; MAX_CLIP_PLANES];
    let mut blocked: u8 = 0;
    let mut time_left = dt;

    for _ in 0..4 {
        if vel == Vec3::ZERO {
            break;
        }
        let end = *origin + time_left * vel;
        let trace = move_world(map, *origin, HULL_MINS, HULL_MAXS, end);

        if trace.allsolid {
            // Trapped in solid.
            *velocity = Vec3::ZERO;
            return 3;
        }
        if trace.fraction > 0.0 {
            *origin = trace.end;
            original = vel;
            numplanes = 0;
        }
        if trace.fraction == 1.0 {
            break; // moved the entire distance
        }
        if trace.normal.z > 0.7 {
            blocked |= 1; // floor
            *grounded = true;
        }
        if trace.normal.z == 0.0 {
            blocked |= 2; // step/wall
            *steptrace = Some(trace);
        }

        time_left -= time_left * trace.fraction;

        if numplanes >= MAX_CLIP_PLANES {
            *velocity = Vec3::ZERO;
            return 3;
        }
        planes[numplanes] = trace.normal;
        numplanes += 1;

        // Slide: modify the original velocity so it parallels all planes.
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
                vel = nv;
                break;
            }
            i += 1;
            if i >= numplanes {
                // Go along the crease of two planes.
                if numplanes != 2 {
                    *velocity = Vec3::ZERO;
                    return 7;
                }
                let dir = planes[0].cross(planes[1]);
                vel = dir * dir.dot(original);
                break;
            }
        }
        *velocity = vel;

        // Against the original direction: stop dead.
        if vel.dot(primal) <= 0.0 {
            *velocity = Vec3::ZERO;
            return blocked;
        }
    }

    *velocity = vel;
    blocked
}

/// SV_ClipVelocity; `blocked` bits: 1 = floor (normal.z > 0), 2 = step/wall
/// (normal.z == 0).
fn clip_velocity(in_v: Vec3, normal: Vec3, overbounce: f32) -> (Vec3, u8) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsp::{Model, Node, Plane, CONTENTS_EMPTY, CONTENTS_SOLID};

    /// One 6-plane box clipnode ladder (same construction as the server's
    /// testmap): points on the `inside` side of all planes read `inside`,
    /// anything else reads `outside`. `inside`/`outside` may be contents
    /// values or the root of another ladder to graft a sub-box into the tree.
    fn box6(
        planes: &mut Vec<Plane>,
        clipnodes: &mut Vec<ClipNode>,
        bmin: [f32; 3],
        bmax: [f32; 3],
        inside: i32,
        outside: i32,
    ) -> i32 {
        let base = clipnodes.len();
        for i in 0..6 {
            let axis = i >> 1;
            let mut normal = [0.0; 3];
            normal[axis] = 1.0;
            let dist = if i & 1 == 0 { bmax[axis] } else { bmin[axis] };
            planes.push(Plane { normal, dist });
            let side = i & 1;
            let mut ch = [0i32; 2];
            ch[side] = outside;
            ch[side ^ 1] = if i == 5 {
                inside
            } else {
                (base + i + 1) as i32
            };
            clipnodes.push(ClipNode {
                plane: planes.len() - 1,
                children: ch,
            });
        }
        base as i32
    }

    /// Test world: a 512x512x256 room whose hull-1 clip box (origin space)
    /// pins the player feet to x/y in [16,496], z in [24,224]; a solid step
    /// slab (z 24..42, one STEPSIZE) is grafted into the room ladder so the
    /// world-only sweeps collide with it too.
    fn room_map() -> Map {
        let mut planes: Vec<Plane> = Vec::new();
        let mut clipnodes: Vec<ClipNode> = Vec::new();

        let step = box6(
            &mut planes,
            &mut clipnodes,
            [320.0, 240.0, 24.0],
            [352.0, 272.0, 42.0],
            CONTENTS_SOLID,
            CONTENTS_EMPTY,
        );
        let h1 = box6(
            &mut planes,
            &mut clipnodes,
            [16.0, 16.0, 24.0],
            [496.0, 496.0, 224.0],
            step,
            CONTENTS_SOLID,
        );
        let world = box6(
            &mut planes,
            &mut clipnodes,
            [0.0, 0.0, 0.0],
            [512.0, 512.0, 256.0],
            CONTENTS_EMPTY,
            CONTENTS_SOLID,
        );

        let room_model = Model {
            mins: [0.0, 0.0, 0.0],
            maxs: [512.0, 512.0, 128.0],
            origin: [0.0, 0.0, 0.0],
            headnodes: [world, h1, -1, -1],
            first_face: 0,
            num_faces: 0,
            trigger: false,
        };

        Map {
            spawn: [256.0, 256.0, 100.0],
            yaw: 0.0,
            surfaces: Vec::new(),
            textures: Vec::new(),
            models: vec![room_model],
            nodes: vec![Node {
                plane: 0,
                children: [0, 1],
                first_face: 0,
                num_faces: 0,
            }],
            leafs: Vec::new(),
            planes,
            clipnodes,
            entities: Vec::new(),
        }
    }

    fn walk(forward: f32, jump: bool) -> Cmd {
        Cmd {
            angles: [0.0, 0.0, 0.0],
            forward,
            jump,
            ..Cmd::default()
        }
    }

    /// Standing authoritative state at `feet` with the given `ack`
    /// (eye = feet + 22, grounded, no velocity).
    fn standing(map: &str, feet: [f32; 3], ack: u32) -> PlayerState {
        PlayerState {
            map: map.to_string(),
            health: 100.0,
            eye: [feet[0], feet[1], feet[2] + VIEW_OFS],
            velocity: [0.0; 3],
            grounded: true,
            ack,
            ..PlayerState::default()
        }
    }

    #[test]
    fn responds_before_send_and_reconciles_without_double_movement() {
        let map = room_map();
        let mut p = Prediction::default();
        let mut state = standing("test", [256., 256., 24.], 0);
        let cmd = walk(1., false);
        let first = p.update(&map, &state, &cmd, 0, 0.016);
        assert!(first[0] > state.eye[0]);
        let sent = p.update(&map, &state, &cmd, 1, 0.01);
        assert!(sent[0] > first[0]);
        assert_eq!(sent, p.update(&map, &state, &cmd, 1, 0.0));
        state.ack = 1;
        state.eye[0] = 260.;
        assert_eq!(p.update(&map, &state, &cmd, 1, 0.), state.eye);
    }

    #[test]
    fn wall_contact_does_not_raise_the_camera() {
        let map = room_map();
        let mut p = Prediction::default();
        let state = standing("test", [495., 128., 24.], 0);
        let eye = p.update(&map, &state, &walk(1., false), 1, 0.05);
        assert!(
            eye[0] <= 496. && (eye[2] - state.eye[2]).abs() < 0.1,
            "{eye:?}"
        );
    }

    #[test]
    fn small_correction_decays_but_teleport_snaps() {
        let map = room_map();
        let mut p = Prediction::default();
        let mut state = standing("test", [128., 128., 24.], 0);
        let idle = Cmd::default();
        p.update(&map, &state, &idle, 1, 0.016);
        state.eye[0] += 5.;
        state.ack = 1;
        let corrected = p.update(&map, &state, &idle, 2, 0.016);
        assert!(corrected[0] > 128. && corrected[0] < 133.);
        assert!(p.update(&map, &state, &idle, 3, 0.016)[0] > corrected[0]);
        state.eye[0] = 400.;
        assert_eq!(p.update(&map, &state, &idle, 4, 0.016)[0], 400.);
    }

    #[test]
    fn falls_to_floor_without_crossing_it() {
        let map = room_map();
        let mut p = Prediction::default();
        let state = standing("test", [256., 256., 100.], 0);
        let mut eye = state.eye;
        for seq in 1..=12 {
            eye = p.update(&map, &state, &Cmd::default(), seq, 0.05);
        }
        assert!((eye[2] - 46.).abs() < 0.1, "{eye:?}");
    }
}
