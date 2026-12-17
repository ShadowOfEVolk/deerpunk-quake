//! Ports of id Software Quake's `sv_move.c` monster movement primitives
//! (SV_movestep / SV_StepDirection / SV_CheckBottom / SV_NewChaseDir /
//! SV_MoveToGoal / SV_CloseEnough) on top of move_physics' `Phys` trait.

use std::f32::consts::PI;

use glam::Vec3;
use quake_common::bsp::{CONTENTS_EMPTY, CONTENTS_SOLID};

use super::bsp::sv_move;
use super::move_physics::{
    anglemod, entity_abs, link, point_contents, Phys, FL_FLY, FL_ONGROUND, FL_PARTIALGROUND,
    FL_SWIM, STEPSIZE,
};

/// SV_CheckBottom: is there ground within two STEPSIZE below this entity?
pub(super) fn check_bottom<P: Phys>(p: &mut P, id: usize) -> bool {
    let origin = p.origin(id);
    let mins = origin + p.mins(id);
    let maxs = origin + p.maxs(id);

    // easy way: all 4 corners at mins.z - 1 must be solid world
    let mut all_solid = true;
    'easy: for xs in [mins.x, maxs.x] {
        for ys in [mins.y, maxs.y] {
            if point_contents(p, Vec3::new(xs, ys, mins.z - 1.0)) != CONTENTS_SOLID {
                all_solid = false;
                break 'easy;
            }
        }
    }
    if all_solid {
        return true;
    }

    // realcheck: drop a zero-size trace from the center, then check corners
    let mut start = Vec3::new((mins.x + maxs.x) * 0.5, (mins.y + maxs.y) * 0.5, mins.z);
    let mut stop = start;
    stop.z = start.z - 2.0 * STEPSIZE;
    let mut tr = sv_move(p, start, Vec3::ZERO, Vec3::ZERO, stop, true, id);
    if tr.fraction == 1.0 {
        return false; // no ground
    }
    let mid = tr.end.z;
    let mut bottom = tr.end.z;

    for xs in [maxs.x, mins.x] {
        for ys in [maxs.y, mins.y] {
            start = Vec3::new(xs, ys, mins.z);
            stop = start;
            stop.z = start.z - 2.0 * STEPSIZE;
            tr = sv_move(p, start, Vec3::ZERO, Vec3::ZERO, stop, true, id);
            if tr.fraction != 1.0 && tr.end.z > bottom {
                bottom = tr.end.z;
            }
            if tr.fraction == 1.0 || mid - tr.end.z > STEPSIZE {
                return false;
            }
        }
    }
    true
}

/// SV_movestep: one AI step of `mv`; false when the move is blocked.
///
/// Swimmers/flyers move freely (with an enemy-relative z nudge); walkers drop
/// down from a step height above the target position so they can climb steps.
pub(super) fn movestep<P: Phys>(p: &mut P, id: usize, mv: Vec3, relink: bool) -> bool {
    let oldorg = p.origin(id);
    let mut neworg = oldorg + mv;
    let flags = p.num(id, "flags") as i32;

    if flags & (FL_SWIM | FL_FLY) != 0 {
        for i in 0..2 {
            neworg = oldorg + mv;
            if i == 0 && p.ent_num(id, "enemy") != 0 {
                let dz = p.origin(id).z - p.origin(p.ent_num(id, "enemy")).z;
                if dz > 40.0 {
                    neworg.z -= 8.0;
                }
                if dz < 30.0 {
                    neworg.z += 8.0;
                }
            }
            let tr = sv_move(p, p.origin(id), p.mins(id), p.maxs(id), neworg, false, id);
            if tr.fraction == 1.0 {
                if flags & FL_SWIM != 0 && point_contents(p, tr.end) == CONTENTS_EMPTY {
                    return false; // swimmer left water
                }
                p.set_vec(id, "origin", tr.end);
                if relink {
                    link(p, id, true);
                }
                return true;
            }
            if p.ent_num(id, "enemy") == 0 {
                break;
            }
        }
        return false;
    }

    // walker: push down from a step height above the wished position
    neworg.z += STEPSIZE;
    let mut end = neworg;
    end.z -= STEPSIZE * 2.0;
    let mut tr = sv_move(p, neworg, p.mins(id), p.maxs(id), end, false, id);
    if tr.allsolid {
        return false; // trapped in another solid
    }
    if tr.startsolid {
        neworg.z -= STEPSIZE;
        tr = sv_move(p, neworg, p.mins(id), p.maxs(id), end, false, id);
        if tr.allsolid || tr.startsolid {
            return false;
        }
    }

    if tr.fraction == 1.0 {
        // walked off an edge; a partial-ground entity just slides along
        if flags & FL_PARTIALGROUND != 0 {
            p.set_vec(id, "origin", p.origin(id) + mv);
            if relink {
                link(p, id, true);
            }
            let mut f = p.num(id, "flags") as i32;
            f &= !FL_ONGROUND;
            p.set_num(id, "flags", f as f32);
            return true;
        }
        return false;
    }

    p.set_vec(id, "origin", tr.end);
    if !check_bottom(p, id) {
        if flags & FL_PARTIALGROUND != 0 {
            if relink {
                link(p, id, true);
            }
            return true;
        }
        p.set_vec(id, "origin", oldorg);
        return false;
    }

    if flags & FL_PARTIALGROUND != 0 {
        let mut f = p.num(id, "flags") as i32;
        f &= !FL_PARTIALGROUND;
        p.set_num(id, "flags", f as f32);
    }
    p.set_ent(id, "groundentity", tr.entity);
    if relink {
        link(p, id, true);
    }
    true
}

/// SV_StepDirection: try a `dist`-length step at `yaw` degrees; rejects the
/// step (origin reverts) if the monster hasn't physically turned that far.
pub(super) fn stepdirection<P: Phys>(p: &mut P, id: usize, yaw: f32, dist: f32) -> bool {
    p.set_num(id, "ideal_yaw", yaw);
    // PF_changeyaw (the visual turn) is handled by the wiring/builtins.
    let rad = yaw * PI / 180.0;
    let mv = Vec3::new(rad.cos() * dist, rad.sin() * dist, 0.0);
    let oldorigin = p.origin(id);
    if movestep(p, id, mv, false) {
        let delta = anglemod(p.vec(id, "angles").y - yaw);
        if delta > 45.0 && delta < 315.0 {
            p.set_vec(id, "origin", oldorigin); // not turned far enough
        }
        link(p, id, true);
        return true;
    }
    link(p, id, true);
    false
}

/// SV_CloseEnough: do the two boxes (link-style abs bounds plus margin
/// `dist`) overlap on all three axes?
pub(super) fn close_enough<P: Phys>(p: &P, ent: usize, goal: usize, dist: f32) -> bool {
    let (ga, gb) = entity_abs(p, goal);
    let (ea, eb) = entity_abs(p, ent);
    for i in 0..3 {
        if ga[i] > eb[i] + dist {
            return false;
        }
        if gb[i] < ea[i] - dist {
            return false;
        }
    }
    true
}

/// SV_NewChaseDir: pick a movement yaw toward `enemy` (direct route, cardinal
/// axes, old direction, then a random sweep). DI_NODIR = -1.
pub(super) fn new_chase_dir<P: Phys>(p: &mut P, actor: usize, enemy: usize, dist: f32) {
    const DI_NODIR: i32 = -1;

    let olddir = anglemod(((p.num(actor, "ideal_yaw") as i32 / 45) * 45) as f32);
    let turnaround = anglemod(olddir - 180.0);

    let eo = p.origin(enemy);
    let ao = p.origin(actor);
    let deltax = eo.x - ao.x;
    let deltay = eo.y - ao.y;

    // d[1] = x-axis, d[2] = y-axis (d[0] is unused, a C quirk kept as-is)
    let mut d = [0i32; 3];
    if deltax > 10.0 {
        d[1] = 0;
    } else if deltax < -10.0 {
        d[1] = 180;
    } else {
        d[1] = DI_NODIR;
    }
    if deltay < -10.0 {
        d[2] = 270;
    } else if deltay > 10.0 {
        d[2] = 90;
    } else {
        d[2] = DI_NODIR;
    }

    // try the direct diagonal route
    if d[1] != DI_NODIR && d[2] != DI_NODIR {
        let tdir: i32 = if d[1] == 0 {
            if d[2] == 90 {
                45
            } else {
                315
            }
        } else if d[2] == 90 {
            135
        } else {
            215
        };
        if tdir as f32 != turnaround && stepdirection(p, actor, tdir as f32, dist) {
            return;
        }
    }

    // try other directions, biased toward the larger delta axis
    if (p.random01() * 4.0) as i32 & 1 != 0 || deltay.abs() > deltax.abs() {
        d.swap(1, 2);
    }
    if d[1] != DI_NODIR && d[1] as f32 != turnaround && stepdirection(p, actor, d[1] as f32, dist) {
        return;
    }
    if d[2] != DI_NODIR && d[2] as f32 != turnaround && stepdirection(p, actor, d[2] as f32, dist) {
        return;
    }

    // no direct path: old direction, then a random sweep of the compass
    if olddir != DI_NODIR as f32 && stepdirection(p, actor, olddir, dist) {
        return;
    }
    if (p.random01() * 2.0) as i32 & 1 != 0 {
        for tdir in (0i16..=315).step_by(45) {
            if tdir as f32 != turnaround && stepdirection(p, actor, tdir as f32, dist) {
                return;
            }
        }
    } else {
        for tdir in (0i16..=315).step_by(45).rev() {
            if tdir as f32 != turnaround && stepdirection(p, actor, tdir as f32, dist) {
                return;
            }
        }
    }
    if turnaround != DI_NODIR as f32 && stepdirection(p, actor, turnaround, dist) {
        return;
    }

    p.set_num(actor, "ideal_yaw", olddir); // can't move
                                           // a bridge may have been pulled out from under the monster
    if !check_bottom(p, actor) {
        let mut f = p.num(actor, "flags") as i32;
        f |= FL_PARTIALGROUND;
        p.set_num(actor, "flags", f as f32);
    }
}

/// PF_MoveToGoal (engine part): walk toward `goalentity`, turning as needed.
pub(super) fn movetogoal<P: Phys>(p: &mut P, id: usize, dist: f32) -> bool {
    if p.num(id, "flags") as i32 & (FL_ONGROUND | FL_FLY | FL_SWIM) == 0 {
        return false;
    }
    let goal = p.ent_num(id, "goalentity");
    let enemy = p.ent_num(id, "enemy");
    if enemy != 0 && close_enough(p, id, goal, dist) {
        return true;
    }
    if (p.random01() * 4.0) as i32 & 3 == 1 || !stepdirection(p, id, p.num(id, "ideal_yaw"), dist) {
        new_chase_dir(p, id, goal, dist);
    }
    true
}
