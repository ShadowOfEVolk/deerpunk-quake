//! Ports of id Software Quake's `sv_phys.c` / `sv_user.c` movement helpers.
//!
//! World queries go through the sibling `bsp` module's `TraceWorld`/`sv_move`;
//! entity fields go through the `Phys` trait (wired to the real host entity
//! table and to the test `Mini`). Player input motion (SV_ClientThink /
//! AirMove / WaterMove / friction / accelerate / jump) is handled above this
//! module by the wiring agent.

use std::f32::consts::PI;

use glam::Vec3;
use quake_common::bsp::{CONTENTS_EMPTY, CONTENTS_SOLID, CONTENTS_WATER};

use super::bsp::sv_move;
pub(super) use super::bsp::{
    Trace, TraceWorld, SOLID_BBOX, SOLID_BSP, SOLID_NOT, SOLID_SLIDEBOX, SOLID_TRIGGER,
};

// ---------------------------------------------------------------------------
// constants
// ---------------------------------------------------------------------------

pub(super) const MOVETYPE_NONE: i32 = 0;
pub(super) const MOVETYPE_WALK: i32 = 3;
pub(super) const MOVETYPE_STEP: i32 = 4;
pub(super) const MOVETYPE_FLY: i32 = 5;
pub(super) const MOVETYPE_TOSS: i32 = 6;
pub(super) const MOVETYPE_FLYMISSILE: i32 = 9;
pub(super) const MOVETYPE_BOUNCE: i32 = 10;
pub(super) const MOVETYPE_PUSH: i32 = 7;
pub(super) const MOVETYPE_NOCLIP: i32 = 8;

pub(super) const FL_FLY: i32 = 1;
pub(super) const FL_SWIM: i32 = 2;
pub(super) const FL_CLIENT: i32 = 8;
pub(super) const FL_INWATER: i32 = 16;
pub(super) const FL_MONSTER: i32 = 32;
pub(super) const FL_ONGROUND: i32 = 512;
pub(super) const FL_PARTIALGROUND: i32 = 1024;
pub(super) const FL_WATERJUMP: i32 = 2048;
pub(super) const FL_ITEM: i32 = 4096;

pub(super) const SV_GRAVITY: f32 = 800.0;
pub(super) const SV_FRICTION: f32 = 4.0;
pub(super) const SV_STOPSPEED: f32 = 100.0;
pub(super) const SV_EDGEFRICTION: f32 = 2.0;
pub(super) const SV_MAXSPEED: f32 = 320.0;
pub(super) const SV_ACCELERATE: f32 = 10.0;
pub(super) const SV_MAXVELOCITY: f32 = 2000.0;

pub(super) const STEPSIZE: f32 = 18.0;
pub(super) const STOP_EPSILON: f32 = 0.1;
pub(super) const MAX_CLIP_PLANES: usize = 5;

// ---------------------------------------------------------------------------
// entity abstraction
// ---------------------------------------------------------------------------

/// Engine-side entity contract. `num`/`vec`/`ent_num` are float-field
/// accessors mirroring `ent->v.*` (an entity field is a float in the QC model;
/// `groundentity`/`enemy`/`goalentity` hold entity ids as floats).
pub(super) trait Phys: TraceWorld {
    fn num(&self, id: usize, key: &str) -> f32;
    fn vec(&self, id: usize, key: &str) -> Vec3;
    /// Read an entity-typed float field (groundentity, enemy, goalentity).
    fn ent_num(&self, id: usize, key: &str) -> usize;
    fn set_num(&mut self, id: usize, key: &str, v: f32);
    fn set_vec(&mut self, id: usize, key: &str, v: Vec3);
    fn set_ent(&mut self, id: usize, key: &str, v: usize);
    /// Non-null function field (touch/blocked).
    fn has_fn(&self, id: usize, key: &str) -> bool;
    fn time(&self) -> f32;
    fn random01(&mut self) -> f32;
    fn sound(&mut self, name: &str, origin: Vec3, volume: f32, attenuation: f32);
    /// Engine SV_Impact / TouchLinks dispatch (deferred to the wiring agent).
    fn touch(&mut self, a: usize, b: usize);
    fn blocked(&mut self, pusher: usize, blocker: usize);
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

pub(super) fn anglemod(a: f32) -> f32 {
    ((a % 360.0) + 360.0) % 360.0
}

/// SV_PointContents over the world model's hull 0 clipnode tree.
///
/// Mirrors `Map::hull_contents`: walk headnodes[0]; negative children are
/// contents values; out-of-range indexes resolve to solid.
pub(super) fn point_contents<P: Phys>(p: &P, pos: Vec3) -> i32 {
    let map = p.map();
    let Some(&root) = map.models.get(0).map(|m| &m.headnodes[0]) else {
        return CONTENTS_EMPTY; // no world model loaded
    };
    let mut idx = root;
    for _ in 0..=map.clipnodes.len() {
        if idx < 0 {
            return idx;
        }
        let Some(node) = map.clipnodes.get(idx as usize) else {
            return CONTENTS_SOLID;
        };
        let Some(pl) = map.planes.get(node.plane) else {
            return CONTENTS_SOLID;
        };
        let dot = pos.x * pl.normal[0] + pos.y * pl.normal[1] + pos.z * pl.normal[2] - pl.dist;
        idx = node.children[if dot < 0.0 { 1 } else { 0 }];
    }
    CONTENTS_SOLID
}

/// Mirrors the absmin/absmax `link` stores: origin+mins/maxs expanded by the
/// item rule (±15 on x/y for FL_ITEM) or ±1 elsewhere.
pub(super) fn entity_abs<P: Phys>(p: &P, id: usize) -> (Vec3, Vec3) {
    let o = p.origin(id);
    let mut amin = o + p.mins(id);
    let mut amax = o + p.maxs(id);
    if p.num(id, "flags") as i32 & FL_ITEM != 0 {
        amin.x -= 15.0;
        amin.y -= 15.0;
        amax.x += 15.0;
        amax.y += 15.0;
    } else {
        amin -= Vec3::ONE;
        amax += Vec3::ONE;
    }
    (amin, amax)
}

// ---------------------------------------------------------------------------
// velocity / gravity / water
// ---------------------------------------------------------------------------

/// SV_CheckVelocity: per-axis NaN->0 and clamp to ±SV_MAXVELOCITY.
pub(super) fn check_velocity<P: Phys>(p: &mut P, id: usize) {
    let v = p.vec(id, "velocity");
    let mut nv = Vec3::ZERO;
    for i in 0..3 {
        let mut c = v[i];
        if c.is_nan() {
            c = 0.0;
        }
        nv[i] = c.clamp(-SV_MAXVELOCITY, SV_MAXVELOCITY);
    }
    p.set_vec(id, "velocity", nv);
}

/// SV_AddGravity; missing/trailing gravity field reads as 1.0.
pub(super) fn add_gravity<P: Phys>(p: &mut P, id: usize, dt: f32) {
    let mut g = p.num(id, "gravity");
    if g == 0.0 {
        g = 1.0;
    }
    let mut vel = p.vec(id, "velocity");
    vel.z -= g * SV_GRAVITY * dt;
    p.set_vec(id, "velocity", vel);
}

/// SV_CheckWater; returns true when waterlevel >= 2.
pub(super) fn check_water<P: Phys>(p: &mut P, id: usize) -> bool {
    let origin = p.origin(id);
    let mins_z = p.mins(id).z;
    let mut point = origin + Vec3::new(0.0, 0.0, mins_z + 1.0);
    let mut cont = point_contents(p, point);
    let mut waterlevel: i32 = 0;
    let mut watertype = CONTENTS_EMPTY as f32;
    if cont <= CONTENTS_WATER {
        watertype = cont as f32;
        waterlevel = 1;
        point.z = origin.z + (mins_z + p.maxs(id).z) * 0.5;
        cont = point_contents(p, point);
        if cont <= CONTENTS_WATER {
            waterlevel = 2;
            point.z = origin.z + p.vec(id, "view_ofs").z;
            cont = point_contents(p, point);
            if cont <= CONTENTS_WATER {
                waterlevel = 3;
            }
        }
    }
    p.set_num(id, "waterlevel", waterlevel as f32);
    p.set_num(id, "watertype", watertype);
    waterlevel >= 2
}

/// SV_CheckWaterTransition: plays a splash when the entity crosses a water
/// boundary, updates watertype/waterlevel (waterlevel is set to the contents
/// value on the way out, exactly like Quake).
pub(super) fn check_water_transition<P: Phys>(p: &mut P, id: usize) {
    let cont = point_contents(p, p.origin(id));
    let watertype = p.num(id, "watertype");
    if watertype == 0.0 {
        p.set_num(id, "watertype", cont as f32);
        p.set_num(id, "waterlevel", 1.0);
        return;
    }
    if cont <= CONTENTS_WATER {
        if watertype == CONTENTS_EMPTY as f32 {
            p.sound("misc/h2ohit1.wav", p.origin(id), 255.0, 1.0);
        }
        p.set_num(id, "watertype", cont as f32);
        p.set_num(id, "waterlevel", 1.0);
    } else {
        if watertype != CONTENTS_EMPTY as f32 {
            p.sound("misc/h2ohit1.wav", p.origin(id), 255.0, 1.0);
        }
        p.set_num(id, "watertype", CONTENTS_EMPTY as f32);
        p.set_num(id, "waterlevel", cont as f32);
    }
}

// ---------------------------------------------------------------------------
// hull / linking
// ---------------------------------------------------------------------------

/// SV_TestEntityPosition: true when the entity starts inside solid.
pub(super) fn test_position<P: Phys>(p: &P, id: usize) -> bool {
    let tr = sv_move(
        p,
        p.origin(id),
        p.mins(id),
        p.maxs(id),
        p.origin(id),
        false,
        id,
    );
    tr.startsolid
}

/// SV_LinkEdict (physics part): maintain absmin/absmax and touch triggers.
pub(super) fn link<P: Phys>(p: &mut P, id: usize, touch_triggers: bool) {
    if id == 0 || !p.alive(id) {
        return;
    }
    let (amin, amax) = entity_abs(p, id);
    p.set_vec(id, "absmin", amin);
    p.set_vec(id, "absmax", amax);
    if p.solid(id) == SOLID_NOT {
        return;
    }
    if touch_triggers {
        touch_links(p, id);
    }
}

/// SV_TouchLinks (linear scan): fire `touch` on every trigger whose stored
/// absmin/absmax (recomputed here with `entity_abs`) overlaps the mover's.
pub(super) fn touch_links<P: Phys>(p: &mut P, mover: usize) {
    for t in 1..=p.len() {
        if !p.alive(t) || t == mover {
            continue;
        }
        if p.solid(t) != SOLID_TRIGGER || !p.has_fn(t, "touch") {
            continue;
        }
        let (a, b) = entity_abs(p, t);
        let (c, d) = entity_abs(p, mover);
        if c.x > b.x || c.y > b.y || c.z > b.z || d.x < a.x || d.y < a.y || d.z < a.z {
            continue;
        }
        p.touch(t, mover);
    }
}

/// SV_Impact: run the two touch functions if present and not SOLID_NOT.
pub(super) fn impact<P: Phys>(p: &mut P, e1: usize, e2: usize) {
    if p.has_fn(e1, "touch") && p.solid(e1) != SOLID_NOT {
        p.touch(e1, e2);
    }
    if p.has_fn(e2, "touch") && p.solid(e2) != SOLID_NOT {
        p.touch(e2, e1);
    }
}

// ---------------------------------------------------------------------------
// movement primitives
// ---------------------------------------------------------------------------

/// SV_ClipVelocity; `blocked` bits: 1 = floor (normal.z > 0), 2 = step/wall
/// (normal.z == 0).
pub(super) fn clip_velocity(in_v: Vec3, normal: Vec3, overbounce: f32) -> (Vec3, u8) {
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

/// SV_PushEntity: move by `push`, relink, and impact whatever was hit.
pub(super) fn push_entity<P: Phys>(p: &mut P, id: usize, push: Vec3) -> Trace {
    let end = p.origin(id) + push;
    let nomonsters = p.solid(id) == SOLID_TRIGGER || p.solid(id) == SOLID_NOT;
    let tr = sv_move(p, p.origin(id), p.mins(id), p.maxs(id), end, nomonsters, id);
    p.set_vec(id, "origin", tr.end);
    link(p, id, true);
    if tr.entity != 0 {
        impact(p, id, tr.entity);
    }
    tr
}

/// SV_FlyMove: bump-slide the entity along its velocity for `time`.
///
/// Returns blocked bits (1 = floor, 2 = wall/step; 3/7 = dead stop). The last
/// wall trace is stored in `steptrace` for SV_WallFriction.
pub(super) fn fly_move<P: Phys>(
    p: &mut P,
    id: usize,
    time: f32,
    steptrace: &mut Option<Trace>,
) -> u8 {
    let mut original = p.vec(id, "velocity");
    let primal = original;
    let mut velocity = original;
    let mut numplanes = 0usize;
    let mut planes = [Vec3::ZERO; MAX_CLIP_PLANES];
    let mut blocked: u8 = 0;
    let mut time_left = time;

    for _bump in 0..4 {
        if velocity == Vec3::ZERO {
            break;
        }
        let end = p.origin(id) + time_left * velocity;
        let trace = sv_move(p, p.origin(id), p.mins(id), p.maxs(id), end, false, id);

        if trace.allsolid {
            // trapped in another solid
            p.set_vec(id, "velocity", Vec3::ZERO);
            return 3;
        }

        if trace.fraction > 0.0 {
            // covered some distance
            p.set_vec(id, "origin", trace.end);
            original = velocity;
            numplanes = 0;
        }

        if trace.fraction == 1.0 {
            break; // moved the entire distance
        }

        // World hits (entity 0) still count as floor/wall for blocked/ONGROUND,
        // but have no QC entity to impact.
        if trace.normal.z > 0.7 {
            blocked |= 1; // floor
            if trace.entity == 0 || p.solid(trace.entity) == SOLID_BSP {
                let mut flags = p.num(id, "flags") as i32;
                flags |= FL_ONGROUND;
                p.set_num(id, "flags", flags as f32);
                p.set_ent(id, "groundentity", trace.entity);
            }
        }
        if trace.normal.z == 0.0 {
            blocked |= 2; // step/wall
            *steptrace = Some(trace);
        }

        if trace.entity != 0 {
            impact(p, id, trace.entity);
            if !p.alive(id) {
                break; // removed by the impact function
            }
        }

        time_left -= time_left * trace.fraction;

        if numplanes >= MAX_CLIP_PLANES {
            p.set_vec(id, "velocity", Vec3::ZERO);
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
                    p.set_vec(id, "velocity", Vec3::ZERO);
                    return 7;
                }
                let dir = planes[0].cross(planes[1]);
                let d = dir.dot(original);
                velocity = dir * d;
                break;
            }
        }
        p.set_vec(id, "velocity", velocity);

        // if the new velocity is against the primal velocity, stop dead
        if velocity.dot(primal) <= 0.0 {
            velocity = Vec3::ZERO;
            p.set_vec(id, "velocity", Vec3::ZERO);
            return blocked;
        }
    }

    p.set_vec(id, "velocity", velocity);
    blocked
}

/// SV_WalkMove (player): forward move, then try stepping up onto an obstacle.
pub(super) fn walk_move<P: Phys>(p: &mut P, id: usize, dt: f32) {
    let mut flags = p.num(id, "flags") as i32;
    let oldonground = flags & FL_ONGROUND != 0;
    flags &= !FL_ONGROUND;
    p.set_num(id, "flags", flags as f32);
    let oldorg = p.origin(id);
    let oldvel = p.vec(id, "velocity");

    let mut steptrace = None;
    let mut clip = fly_move(p, id, dt, &mut steptrace);
    if clip & 2 == 0 {
        return; // moved fine
    }
    if !oldonground && p.num(id, "waterlevel") == 0.0 {
        return; // don't stair up while jumping
    }
    if p.num(id, "movetype") as i32 != MOVETYPE_WALK {
        return;
    }
    if p.num(id, "flags") as i32 & FL_WATERJUMP != 0 {
        return;
    }

    let nosteporg = p.origin(id);
    let nostepvel = p.vec(id, "velocity");

    // try moving up and forward to go up a step
    p.set_vec(id, "origin", oldorg); // back to start
    let upmove = Vec3::new(0.0, 0.0, STEPSIZE);
    let downmove = Vec3::new(0.0, 0.0, -STEPSIZE + oldvel.z * dt);
    push_entity(p, id, upmove); // move up
    let mut vel = p.vec(id, "velocity");
    vel.x = oldvel.x;
    vel.y = oldvel.y;
    vel.z = 0.0;
    p.set_vec(id, "velocity", vel);

    clip = fly_move(p, id, dt, &mut steptrace);

    if clip != 0 {
        let o = p.origin(id);
        if (oldorg.x - o.x).abs() < 0.03125 && (oldorg.y - o.y).abs() < 0.03125 {
            clip = try_unstick(p, id, oldvel);
        }
    }

    if clip & 2 != 0 {
        if let Some(st) = steptrace.as_ref() {
            wall_friction(p, id, st);
        }
    }

    let downtrace = push_entity(p, id, downmove); // move down
    if downtrace.normal.z > 0.7 {
        if p.solid(downtrace.entity) == SOLID_BSP || downtrace.entity == 0 {
            let mut f = p.num(id, "flags") as i32;
            f |= FL_ONGROUND;
            p.set_num(id, "flags", f as f32);
            p.set_ent(id, "groundentity", downtrace.entity);
        }
    } else {
        p.set_vec(id, "origin", nosteporg);
        p.set_vec(id, "velocity", nostepvel);
    }
}

/// SV_WallFriction: shave the tangential velocity against a stepped wall using
/// the player's forward view yaw.
pub(super) fn wall_friction<P: Phys>(p: &mut P, id: usize, step: &Trace) {
    let yaw = p.vec(id, "v_angle").y * PI / 180.0;
    let forward = Vec3::new(yaw.cos(), yaw.sin(), 0.0);
    let mut d = step.normal.dot(forward);
    d += 0.5;
    if d >= 0.0 {
        return;
    }
    let i = step.normal.dot(p.vec(id, "velocity"));
    let into = step.normal * i;
    let side = p.vec(id, "velocity") - into;
    let mut vel = p.vec(id, "velocity");
    vel.x = side.x * (1.0 + d);
    vel.y = side.y * (1.0 + d);
    p.set_vec(id, "velocity", vel);
}

/// SV_TryUnstick: shove the entity in 8 directions; first successful shove wins.
pub(super) fn try_unstick<P: Phys>(p: &mut P, id: usize, oldvel: Vec3) -> u8 {
    let oldorg = p.origin(id);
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
        push_entity(p, id, Vec3::new(dx, dy, 0.0));
        let mut vel = p.vec(id, "velocity");
        vel.x = oldvel.x;
        vel.y = oldvel.y;
        vel.z = 0.0;
        p.set_vec(id, "velocity", vel);
        let mut none = None;
        let clip = fly_move(p, id, 0.1, &mut none);
        let o = p.origin(id);
        if (oldorg.x - o.x).abs() > 4.0 || (oldorg.y - o.y).abs() > 4.0 {
            return clip;
        }
        p.set_vec(id, "origin", oldorg);
    }
    p.set_vec(id, "velocity", Vec3::ZERO);
    7
}

/// SV_CheckStuck: fish a stuck entity out of solid along its old origin.
pub(super) fn check_stuck<P: Phys>(p: &mut P, id: usize) {
    if !test_position(p, id) {
        p.set_vec(id, "oldorigin", p.origin(id));
        return;
    }
    let org = p.origin(id);
    p.set_vec(id, "origin", p.vec(id, "oldorigin"));
    if !test_position(p, id) {
        link(p, id, true);
        return;
    }
    for z in 0..18 {
        for i in -1..=1 {
            for j in -1..=1 {
                p.set_vec(id, "origin", org + Vec3::new(i as f32, j as f32, z as f32));
                if !test_position(p, id) {
                    link(p, id, true);
                    return;
                }
            }
        }
    }
    p.set_vec(id, "origin", org);
}

// ---------------------------------------------------------------------------
// per-movetype physics
// ---------------------------------------------------------------------------

/// SV_Physics_Toss (Q1 branch): gravity + spin, bounce off solid.
pub(super) fn toss_physics<P: Phys>(p: &mut P, id: usize, dt: f32) {
    if p.num(id, "flags") as i32 & FL_ONGROUND != 0 {
        return;
    }
    check_velocity(p, id);
    let mt = p.num(id, "movetype") as i32;
    if mt != MOVETYPE_FLY && mt != MOVETYPE_FLYMISSILE {
        add_gravity(p, id, dt);
    }
    p.set_vec(
        id,
        "angles",
        p.vec(id, "angles") + p.vec(id, "avelocity") * dt,
    );

    let delta = p.vec(id, "velocity") * dt;
    let tr = push_entity(p, id, delta);
    if tr.fraction == 1.0 {
        return;
    }
    if !p.alive(id) {
        return;
    }

    let backoff = if mt == MOVETYPE_BOUNCE { 1.5 } else { 1.0 };
    let (nv, _) = clip_velocity(p.vec(id, "velocity"), tr.normal, backoff);
    p.set_vec(id, "velocity", nv);
    if tr.normal.z > 0.7 && (p.vec(id, "velocity").z < 60.0 || mt != MOVETYPE_BOUNCE) {
        let mut flags = p.num(id, "flags") as i32;
        flags |= FL_ONGROUND;
        p.set_num(id, "flags", flags as f32);
        p.set_ent(id, "groundentity", tr.entity);
        p.set_vec(id, "velocity", Vec3::ZERO);
        p.set_vec(id, "avelocity", Vec3::ZERO);
    }
    check_water_transition(p, id);
}

/// SV_Physics_Step (Q1 airborne branch): gravity + fly, land sound.
pub(super) fn step_physics<P: Phys>(p: &mut P, id: usize, dt: f32) {
    let mut hitsound = false;
    if p.num(id, "flags") as i32 & (FL_ONGROUND | FL_FLY | FL_SWIM) == 0 {
        if p.vec(id, "velocity").z < SV_GRAVITY * -0.1 {
            hitsound = true;
        }
        add_gravity(p, id, dt);
        check_velocity(p, id);
        let mut none = None;
        fly_move(p, id, dt, &mut none);
        link(p, id, true);
        if p.num(id, "flags") as i32 & FL_ONGROUND != 0 && hitsound {
            p.sound("demon/dland2.wav", p.origin(id), 255.0, 1.0);
        }
    }
    check_water_transition(p, id);
}

/// SV_Physics_Noclip.
pub(super) fn noclip_physics<P: Phys>(p: &mut P, id: usize, dt: f32) {
    p.set_vec(
        id,
        "angles",
        p.vec(id, "angles") + p.vec(id, "avelocity") * dt,
    );
    p.set_vec(id, "origin", p.origin(id) + p.vec(id, "velocity") * dt);
    link(p, id, false);
}

/// SV_Physics_Pusher without think dispatch (the wiring agent runs thinks).
pub(super) fn pusher_physics<P: Phys>(p: &mut P, id: usize, dt: f32) {
    let movetime = dt;
    if movetime > 0.0 {
        push_move(p, id, movetime);
    }
}

/// SV_PushMove: move a pusher and carry everything standing on / overlapping
/// it; on a blocked passenger, undo and fire the `blocked` function.
pub(super) fn push_move<P: Phys>(p: &mut P, pusher: usize, movetime: f32) {
    let vel = p.vec(pusher, "velocity");
    if vel == Vec3::ZERO {
        p.set_num(pusher, "ltime", p.num(pusher, "ltime") + movetime);
        return;
    }
    let push = vel * movetime;
    let pushorig = p.origin(pusher);
    let fmins = pushorig + p.mins(pusher) + push;
    let fmaxs = pushorig + p.maxs(pusher) + push;
    p.set_vec(pusher, "origin", pushorig + push);
    p.set_num(pusher, "ltime", p.num(pusher, "ltime") + movetime);

    let mut moved: Vec<(usize, Vec3)> = Vec::new();
    for e in 1..=p.len() {
        if !p.alive(e) || e == pusher {
            continue;
        }
        let mt = p.num(e, "movetype") as i32;
        if mt == MOVETYPE_PUSH || mt == MOVETYPE_NONE || mt == MOVETYPE_NOCLIP {
            continue;
        }

        let standing =
            p.num(e, "flags") as i32 & FL_ONGROUND != 0 && p.ent_num(e, "groundentity") == pusher;
        if !standing {
            let emin = p.origin(e) + p.mins(e);
            let emax = p.origin(e) + p.maxs(e);
            if emin.x >= fmaxs.x
                || emin.y >= fmaxs.y
                || emin.z >= fmaxs.z
                || emax.x <= fmins.x
                || emax.y <= fmins.y
                || emax.z <= fmins.z
            {
                continue;
            }
            if !test_position(p, e) {
                continue;
            }
        }

        let entorig = p.origin(e);
        moved.push((e, entorig));
        if mt != MOVETYPE_WALK {
            let mut f = p.num(e, "flags") as i32;
            f &= !FL_ONGROUND;
            p.set_num(e, "flags", f as f32);
        }

        // push with the pusher made non-solid so it can't clip itself
        let oldsolid = p.solid(pusher);
        p.set_num(pusher, "solid", SOLID_NOT as f32);
        push_entity(p, e, push);
        p.set_num(pusher, "solid", oldsolid as f32);

        if test_position(p, e) {
            let (mn, mx) = (p.mins(e), p.maxs(e));
            if mn.x == mx.x && mn.y == mx.y && mn.z == mx.z {
                // zero size can't block anything
            } else if p.solid(e) == SOLID_NOT || p.solid(e) == SOLID_TRIGGER {
                p.set_vec(e, "mins", Vec3::ZERO);
                p.set_vec(e, "maxs", Vec3::ZERO);
                continue;
            } else {
                p.set_vec(e, "origin", entorig);
                link(p, e, true);
                p.set_vec(pusher, "origin", pushorig);
                p.set_num(pusher, "ltime", p.num(pusher, "ltime") - movetime);
                if p.has_fn(pusher, "blocked") {
                    p.blocked(pusher, e);
                }
                for (me, mo) in moved {
                    p.set_vec(me, "origin", mo);
                    link(p, me, false);
                }
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// tests (driven through the testmap Mini mock)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qc::motion::step_ai::{close_enough, movestep, movetogoal};
    use crate::qc::motion::testmap::{self, Mini};
    use glam::Vec3;

    const TOL: f32 = 0.01;

    fn v3(x: f32, y: f32, z: f32) -> Vec3 {
        Vec3::new(x, y, z)
    }

    #[test]
    fn clip_velocity_floor_and_wall() {
        let (out, blocked) = clip_velocity(v3(0.0, 0.0, -20.0), v3(0.0, 0.0, 1.0), 1.0);
        assert_eq!(out, Vec3::ZERO);
        assert_eq!(blocked, 1, "floor block bit");
        let (out, blocked) = clip_velocity(v3(100.0, 0.0, 0.0), v3(1.0, 0.0, 0.0), 1.0);
        assert_eq!(out, Vec3::ZERO);
        assert_eq!(blocked, 2, "wall block bit");
    }

    #[test]
    fn add_gravity_scales_gravity() {
        let mut mini = Mini::new(testmap::room_map());
        let id = mini.spawn(
            v3(256.0, 256.0, 100.0),
            v3(-8.0, -8.0, -8.0),
            v3(8.0, 8.0, 8.0),
            SOLID_BBOX,
            MOVETYPE_TOSS,
            0,
            "",
        );
        add_gravity(&mut mini, id, 0.1);
        let v1 = mini.vec(id, "velocity").z;
        assert!(
            (v1 + 80.0).abs() < TOL,
            "default gravity 1 => -80, got {v1}"
        );
        mini.set_num(id, "gravity", 2.0);
        mini.set_vec(id, "velocity", Vec3::ZERO);
        add_gravity(&mut mini, id, 0.1);
        let v2 = mini.vec(id, "velocity").z;
        assert!((v2 + 160.0).abs() < TOL, "gravity 2 => -160, got {v2}");
    }

    #[test]
    fn check_water_levels() {
        let mut mini = Mini::new(testmap::room_map());
        let in_pool = mini.spawn(
            v3(256.0, 256.0, 10.0),
            Vec3::ZERO,
            Vec3::ZERO,
            SOLID_BBOX,
            MOVETYPE_NONE,
            0,
            "",
        );
        assert!(
            check_water(&mut mini, in_pool),
            "in the pool -> waterlevel >= 2"
        );
        let above = mini.spawn(
            v3(256.0, 256.0, 60.0),
            Vec3::ZERO,
            Vec3::ZERO,
            SOLID_BBOX,
            MOVETYPE_NONE,
            0,
            "",
        );
        assert!(!check_water(&mut mini, above), "above the pool");
    }

    #[test]
    fn toss_drops_and_lands() {
        let mut mini = Mini::new(testmap::room_map());
        let id = mini.spawn(
            v3(256.0, 256.0, 100.0),
            v3(-8.0, -8.0, -8.0),
            v3(8.0, 8.0, 8.0),
            SOLID_BBOX,
            MOVETYPE_TOSS,
            0,
            "",
        );
        for _ in 0..3 {
            toss_physics(&mut mini, id, 0.1);
        }
        let v1 = mini.vec(id, "velocity").z;
        toss_physics(&mut mini, id, 0.1);
        let v2 = mini.vec(id, "velocity").z;
        assert!(
            v2 < v1,
            "acceleration keeps increasing downward, {v1} -> {v2}"
        );

        for _ in 0..500 {
            if mini.num(id, "flags") as i32 & FL_ONGROUND != 0 {
                break;
            }
            toss_physics(&mut mini, id, 0.1);
        }
        assert!(
            mini.num(id, "flags") as i32 & FL_ONGROUND != 0,
            "item never landed"
        );
        let z = mini.origin(id).z;
        assert!(
            (z - 8.0).abs() < 0.5,
            "resting on the floor (bottom = 0), got z {z}"
        );
    }

    #[test]
    fn fly_move_slides_into_wall() {
        let mut mini = Mini::new(testmap::room_map());
        let id = mini.spawn(
            v3(256.0, 256.0, 60.0),
            v3(-16.0, -16.0, -16.0),
            v3(16.0, 16.0, 16.0),
            SOLID_BBOX,
            MOVETYPE_FLY,
            0,
            "",
        );
        mini.set_vec(id, "velocity", v3(100.0, 0.0, 0.0));
        let mut blocked = 0u8;
        let mut none = None;
        for _ in 0..200 {
            blocked = fly_move(&mut mini, id, 0.1, &mut none);
            if blocked & 2 != 0 {
                break;
            }
        }
        assert!(blocked & 2 != 0, "never blocked against the wall");
        let x = mini.origin(id).x;
        assert!(x < 497.0, "stopped at the wall (front=512), got x {x}");
    }

    #[test]
    fn step_physics_falls_to_floor() {
        let mut mini = Mini::new(testmap::room_map());
        let id = mini.spawn(
            v3(256.0, 256.0, 200.0),
            v3(-16.0, -16.0, -24.0),
            v3(16.0, 16.0, 32.0),
            SOLID_BBOX,
            MOVETYPE_STEP,
            0,
            "",
        );
        for _ in 0..400 {
            if mini.num(id, "flags") as i32 & FL_ONGROUND != 0 {
                break;
            }
            step_physics(&mut mini, id, 0.1);
        }
        assert!(
            mini.num(id, "flags") as i32 & FL_ONGROUND != 0,
            "monster never landed"
        );
        let z = mini.origin(id).z;
        assert!(
            (z - 24.0).abs() < 0.5,
            "mins.z=-24 => rest at z 24, got {z}"
        );
    }

    #[test]
    fn pusher_moves_door() {
        let mut mini = Mini::new(testmap::room_map());
        let door = mini.spawn(
            v3(160.0, 304.0, 0.0),
            v3(-32.0, -4.0, 0.0),
            v3(32.0, 4.0, 96.0),
            SOLID_BSP,
            MOVETYPE_PUSH,
            0,
            "*1",
        );
        mini.set_vec(door, "velocity", v3(0.0, 0.0, 50.0));
        for _ in 0..5 {
            pusher_physics(&mut mini, door, 0.1);
        }
        let z = mini.origin(door).z;
        assert!((z - 25.0).abs() < TOL, "5 * 50 * 0.1 = 25, got {z}");
    }

    #[test]
    fn movestep_walks_then_stops_at_door() {
        let mut mini = Mini::new(testmap::room_map());
        let m = mini.spawn(
            v3(256.0, 256.0, 24.0),
            v3(-16.0, -16.0, -24.0),
            v3(16.0, 16.0, 32.0),
            SOLID_BBOX,
            MOVETYPE_STEP,
            FL_ONGROUND,
            "",
        );
        assert!(
            movestep(&mut mini, m, v3(64.0, 0.0, 0.0), true),
            "flat floor step"
        );
        let x = mini.origin(m).x;
        assert!((x - 320.0).abs() < TOL, "moved +64, got x {x}");

        // 96-high door cannot be stepped onto with STEPSIZE 18
        let _door = mini.spawn(
            v3(400.0, 256.0, 0.0),
            v3(-32.0, -4.0, 0.0),
            v3(32.0, 4.0, 96.0),
            SOLID_BSP,
            MOVETYPE_PUSH,
            0,
            "*1",
        );
        assert!(
            !movestep(&mut mini, m, v3(64.0, 0.0, 0.0), true),
            "can't climb a 96-high door"
        );
        let x = mini.origin(m).x;
        assert!(x < 368.0, "stays before the door (absmin 368), got x {x}");
    }

    #[test]
    fn walk_move_steps_up() {
        let mut mini = Mini::new(testmap::room_map());
        // a 16-high step on the floor at x 320..480, y 240..272
        let _step = mini.spawn(
            v3(320.0, 240.0, 0.0),
            Vec3::ZERO,
            v3(160.0, 32.0, 16.0),
            SOLID_BSP,
            MOVETYPE_NONE,
            0,
            "*3",
        );
        let pl = mini.spawn(
            v3(256.0, 256.0, 24.0),
            v3(-16.0, -16.0, -24.0),
            v3(16.0, 16.0, 32.0),
            SOLID_BBOX,
            MOVETYPE_WALK,
            FL_ONGROUND,
            "",
        );
        mini.set_vec(pl, "velocity", v3(300.0, 0.0, 0.0));
        for _ in 0..30 {
            // keep the walker grounded between frames, as engine ground
            // physics would (walk_move clears ONGROUND while it moves)
            let mut f = mini.num(pl, "flags") as i32;
            f |= FL_ONGROUND;
            mini.set_num(pl, "flags", f as f32);
            walk_move(&mut mini, pl, 0.1);
            if mini.origin(pl).z >= 38.0 {
                break;
            }
        }
        let z = mini.origin(pl).z;
        assert!(
            z >= 38.0 && z < 50.0,
            "stepped onto 16-high step (rest z 40), got {z}"
        );
        assert!(mini.origin(pl).x > 300.0, "made forward progress");
    }

    #[test]
    fn pusher_carries_rider() {
        let mut mini = Mini::new(testmap::room_map());
        let plat = mini.spawn(
            v3(128.0, 128.0, 0.0),
            v3(-32.0, -32.0, 0.0),
            v3(32.0, 32.0, 8.0),
            SOLID_BBOX,
            MOVETYPE_PUSH,
            0,
            "",
        );
        mini.set_vec(plat, "velocity", v3(0.0, 0.0, 50.0));
        let rider = mini.spawn(
            v3(128.0, 128.0, 32.0),
            v3(-16.0, -16.0, -24.0),
            v3(16.0, 16.0, 32.0),
            SOLID_BBOX,
            MOVETYPE_WALK,
            FL_ONGROUND,
            "",
        );
        mini.set_ent(rider, "groundentity", plat);

        push_move(&mut mini, plat, 0.1);
        let pz = mini.origin(plat).z;
        let rz = mini.origin(rider).z;
        assert!((pz - 5.0).abs() < TOL, "platform +5, got {pz}");
        assert!((rz - 37.0).abs() < TOL, "rider carried +5, got {rz}");
    }

    #[test]
    fn movetogoal_chases_goal() {
        let mut mini = Mini::new(testmap::room_map());
        let goal = mini.spawn(
            v3(400.0, 400.0, 24.0),
            v3(-8.0, -8.0, -8.0),
            v3(8.0, 8.0, 8.0),
            SOLID_TRIGGER,
            MOVETYPE_NONE,
            0,
            "",
        );
        let m = mini.spawn(
            v3(64.0, 64.0, 24.0),
            v3(-16.0, -16.0, -24.0),
            v3(16.0, 16.0, 32.0),
            SOLID_BBOX,
            MOVETYPE_STEP,
            FL_ONGROUND,
            "",
        );
        mini.set_ent(m, "goalentity", goal);
        mini.set_ent(m, "enemy", goal);

        let start_dist = (mini.origin(m) - mini.origin(goal)).length();
        let mut min_dist = start_dist;
        for _ in 0..600 {
            // simulate the QC monster turning to its ideal yaw (PF_changeyaw)
            let iy = mini.num(m, "ideal_yaw");
            mini.set_vec(m, "angles", v3(0.0, iy, 0.0));
            movetogoal(&mut mini, m, 32.0);
            min_dist = min_dist.min((mini.origin(m) - mini.origin(goal)).length());
            if close_enough(&mini, m, goal, 32.0) {
                break;
            }
        }
        assert!(
            min_dist < 80.0 || start_dist - min_dist > 4.0,
            "monster should approach the goal (start {start_dist:.1}, min {min_dist:.1})"
        );
    }
}
