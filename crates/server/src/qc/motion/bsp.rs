//! BSP collision: faithful port of id Software Quake's `SV_Move`, the world /
//! entity hull sweep (`sv_move.c` / `world.c`).
//!
//! All heavy recursion carries no heap traffic: planes / clipnodes are shared
//! borrowed slices, and the box hull materializes its 6-node ladder on the
//! stack. Every slice access is bounds-guarded so malformed maps never panic.

use glam::Vec3;
use quake_common::bsp::Map;
pub(crate) use quake_common::predict::Trace;
use quake_common::predict::{box_trace, free_trace, hull_trace, move_world, HULL_CLIP};

pub(super) const SOLID_NOT: i32 = 0;
pub(super) const SOLID_TRIGGER: i32 = 1;
pub(super) const SOLID_BBOX: i32 = 2;
pub(super) const SOLID_SLIDEBOX: i32 = 3;
pub(super) const SOLID_BSP: i32 = 4;

/// Immutable view of the simulation the hull sweep collides against.
pub(super) trait TraceWorld {
    fn map(&self) -> &Map;
    /// Total entity slots, including the world (id 0); callers iterate `1..=len`.
    fn len(&self) -> usize;
    fn alive(&self, id: usize) -> bool;
    fn origin(&self, id: usize) -> Vec3;
    fn mins(&self, id: usize) -> Vec3;
    fn maxs(&self, id: usize) -> Vec3;
    fn solid(&self, id: usize) -> i32;
    fn owner(&self, id: usize) -> usize;
    /// `Map::models` index for SOLID_BSP entities (world: None).
    fn brush_model(&self, id: usize) -> Option<usize>;
}

/// Sweep a box against one solid entity. Returns the trace and whether it hit
/// (or began solid). TRIGGER / NOT entities never reach here (sv_move filters).
fn clip_to_entity(
    world: &dyn TraceWorld,
    id: usize,
    start: Vec3,
    mins: Vec3,
    maxs: Vec3,
    end: Vec3,
) -> (Trace, bool) {
    let solid = world.solid(id);
    let sz = maxs - mins;
    let mut h = if sz.x < 3.0 {
        0
    } else if sz.x <= 32.0 {
        1
    } else {
        2
    };

    if solid == SOLID_BSP {
        let m = match world.brush_model(id) {
            Some(i) => i,
            None => return (free_trace(end), false),
        };
        let Some(model) = world.map().models.get(m) else {
            return (free_trace(end), false);
        };
        let mut root = model.headnodes[h];
        if root < 0 {
            h = 0;
            root = model.headnodes[0];
        }
        if root < 0 {
            return (free_trace(end), false);
        }
        let offset = Vec3::from(HULL_CLIP[h][0]) - mins + world.origin(id);
        let tr = hull_trace(
            &world.map().planes,
            &world.map().clipnodes,
            root,
            offset,
            start,
            end,
            root,
            id,
        );
        let hit = tr.fraction < 1.0 || tr.startsolid;
        return (tr, hit);
    }

    // BBOX / SLIDEBOX: an AABB hull expanded by the mover's own extents.
    let hullmins = world.mins(id) - maxs;
    let hullmaxs = world.maxs(id) - mins;
    let offset = world.origin(id);
    let tr = box_trace(hullmins, hullmaxs, start, end, offset, id);
    (tr, tr.fraction < 1.0 || tr.startsolid)
}

/// Sweep a box `start -> end`. Returns the closest hit against the world and
/// every solid entity, both-world-aware (`nomonsters`, owner skip, `passedict`).
pub(super) fn sv_move(
    world: &dyn TraceWorld,
    start: Vec3,
    mins: Vec3,
    maxs: Vec3,
    end: Vec3,
    nomonsters: bool,
    passedict: usize,
) -> Trace {
    let mut best = move_world(world.map(), start, mins, maxs, end);

    // 2. Swept bounds for the cheap rejection pass.
    let bmin = Vec3::new(
        start.x.min(end.x) + mins.x - 1.0,
        start.y.min(end.y) + mins.y - 1.0,
        start.z.min(end.z) + mins.z - 1.0,
    );
    let bmax = Vec3::new(
        start.x.max(end.x) + maxs.x + 1.0,
        start.y.max(end.y) + maxs.y + 1.0,
        start.z.max(end.z) + maxs.z + 1.0,
    );

    // 3. Entity loop.
    for id in 1..=world.len() {
        if !world.alive(id) || id == passedict {
            continue;
        }
        let solid = world.solid(id);
        if solid == SOLID_NOT || solid == SOLID_TRIGGER {
            continue;
        }
        if nomonsters && solid != SOLID_BSP {
            continue;
        }
        let emin = world.origin(id) + world.mins(id);
        let emax = world.origin(id) + world.maxs(id);
        if bmin.x > emax.x
            || bmin.y > emax.y
            || bmin.z > emax.z
            || bmax.x < emin.x
            || bmax.y < emin.y
            || bmax.z < emin.z
        {
            continue;
        }
        if best.allsolid {
            return best; // early exit, as SV_ClipToLinks
        }
        // Owner rules only apply relative to a concrete mover.
        if passedict >= 1 {
            if world.owner(id) == passedict || world.owner(passedict) == id {
                continue;
            }
        }
        let (e, hit) = clip_to_entity(world, id, start, mins, maxs, end);
        if !hit {
            continue;
        }
        let old_start = best.startsolid;
        if e.allsolid || e.startsolid || e.fraction < best.fraction {
            best = e;
            best.entity = id;
            if old_start {
                best.startsolid = true;
            }
        } else if e.startsolid {
            best.startsolid = true;
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qc::motion::testmap::{room_map, Mini};

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }
    fn end_z_in(t: &Trace, lo: f32, hi: f32) -> bool {
        t.end.z >= lo && t.end.z <= hi
    }

    #[test]
    fn point_free_in_open_room() {
        let mut mini = Mini::new(room_map());
        let t = sv_move(
            &mini,
            Vec3::new(256.0, 256.0, 64.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(256.0, 256.0, 64.0),
            false,
            0,
        );
        assert!(close(t.fraction, 1.0));
        assert!(t.inopen && !t.inwater);
        assert_eq!(t.entity, 0);
        assert_eq!(t.end, Vec3::new(256.0, 256.0, 64.0));
    }

    #[test]
    fn point_falls_to_floor() {
        let mut mini = Mini::new(room_map());
        let t = sv_move(
            &mini,
            Vec3::new(256.0, 256.0, 64.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(256.0, 256.0, -10.0),
            false,
            0,
        );
        assert!(close(t.fraction, 64.0 / 74.0));
        assert!(t.normal.z > 0.99);
        assert_eq!(t.entity, 0);
        assert!(end_z_in(&t, 0.0, 0.05));
        assert!(t.inopen);
    }

    #[test]
    fn point_into_wall_x() {
        let mut mini = Mini::new(room_map());
        let t = sv_move(
            &mini,
            Vec3::new(256.0, 256.0, 64.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(1000.0, 256.0, 64.0),
            false,
            0,
        );
        assert!(close(t.fraction, 256.0 / 744.0));
        assert!(t.normal.x < -0.99);
    }

    #[test]
    fn player_box_hits_ceiling() {
        let mut mini = Mini::new(room_map());
        let mins = Vec3::new(-16.0, -16.0, -24.0);
        let maxs = Vec3::new(16.0, 16.0, 32.0);
        // Hull1 top is the room ceiling in origin space (256 - clip 32 = 224).
        let t = sv_move(
            &mini,
            Vec3::new(256.0, 256.0, 64.0),
            mins,
            maxs,
            Vec3::new(256.0, 256.0, 300.0),
            false,
            0,
        );
        assert!(t.fraction >= 0.67 && t.fraction <= 0.69);
        assert!(t.normal.z < -0.99);
        assert!(!t.startsolid);
    }

    #[test]
    fn water_flags() {
        let mut mini = Mini::new(room_map());
        let t = sv_move(
            &mini,
            Vec3::new(256.0, 256.0, 5.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(256.0, 256.0, 5.0),
            false,
            0,
        );
        assert!(t.inwater && !t.inopen);
        let t = sv_move(
            &mini,
            Vec3::new(256.0, 256.0, 50.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(256.0, 256.0, 50.0),
            false,
            0,
        );
        assert!(t.inopen && !t.inwater);
    }

    #[test]
    fn startsolid_in_floor() {
        let mut mini = Mini::new(room_map());
        let t = sv_move(
            &mini,
            Vec3::new(256.0, 256.0, -10.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(256.0, 256.0, -10.0),
            false,
            0,
        );
        assert!(t.startsolid && t.allsolid);
    }

    #[test]
    fn box_vs_door_entity() {
        let mut mini = Mini::new(room_map());
        let door = mini.spawn(
            Vec3::new(160.0, 304.0, 0.0),
            Vec3::new(-32.0, -4.0, 0.0),
            Vec3::new(32.0, 4.0, 96.0),
            SOLID_BSP,
            7,
            0,
            "*1",
        );
        let t = sv_move(
            &mini,
            Vec3::new(160.0, 304.0, 100.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(160.0, 304.0, -20.0),
            false,
            0,
        );
        assert!(close(t.fraction, 4.0 / 120.0));
        assert!(t.normal.z > 0.99);
        assert_eq!(t.entity, door);
    }

    #[test]
    fn nomonsters_skips_bbox() {
        let mut mini = Mini::new(room_map());
        let _monster = mini.spawn(
            Vec3::new(170.0, 304.0, 50.0),
            Vec3::new(-16.0, -16.0, -24.0),
            Vec3::new(16.0, 16.0, 32.0),
            SOLID_BBOX,
            0,
            0,
            "monsters/ogre.mdl",
        );
        let t = sv_move(
            &mini,
            Vec3::new(100.0, 304.0, 50.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(170.0, 304.0, 50.0),
            false,
            0,
        );
        assert!(t.fraction < 1.0);
        assert_ne!(t.entity, 0);
        assert!(t.inopen);
        let t = sv_move(
            &mini,
            Vec3::new(100.0, 304.0, 50.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(170.0, 304.0, 50.0),
            true,
            0,
        );
        assert!(close(t.fraction, 1.0));
        assert_eq!(t.entity, 0);
        assert!(t.inopen);
    }

    #[test]
    fn owner_skip() {
        let mut mini = Mini::new(room_map());
        let marker = mini.spawn(
            Vec3::new(500.0, 500.0, 500.0),
            Vec3::ZERO,
            Vec3::ZERO,
            SOLID_NOT,
            0,
            0,
            "",
        );
        let monster = mini.spawn(
            Vec3::new(170.0, 304.0, 50.0),
            Vec3::new(-16.0, -16.0, -24.0),
            Vec3::new(16.0, 16.0, 32.0),
            SOLID_BBOX,
            0,
            0,
            "monsters/ogre.mdl",
        );
        super::super::Phys::set_ent(&mut mini, monster, "owner", marker);
        let t = sv_move(
            &mini,
            Vec3::new(100.0, 304.0, 50.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(170.0, 304.0, 50.0),
            false,
            marker,
        );
        assert!(close(t.fraction, 1.0));
        assert_eq!(t.entity, 0);
    }

    #[test]
    fn trigger_never_clips() {
        let mut mini = Mini::new(room_map());
        let _trigger = mini.spawn(
            Vec3::new(160.0, 304.0, 50.0),
            Vec3::new(-64.0, -64.0, -24.0),
            Vec3::new(64.0, 64.0, 32.0),
            SOLID_TRIGGER,
            0,
            0,
            "",
        );
        let t = sv_move(
            &mini,
            Vec3::new(100.0, 304.0, 50.0),
            Vec3::ZERO,
            Vec3::ZERO,
            Vec3::new(300.0, 304.0, 50.0),
            false,
            0,
        );
        assert!(close(t.fraction, 1.0));
        assert_eq!(t.entity, 0);
    }
}
