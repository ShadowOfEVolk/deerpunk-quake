// SPDX-License-Identifier: GPL-2.0-or-later

//! BSP hull sweeps shared by server and prediction, and the replay collision
//! context built from the authoritative brushes accompanying each ACK.

use glam::Vec3;

use crate::bsp::{ClipNode, Map, Plane, CONTENTS_SOLID};
use crate::game::{BrushState, Cmd, MAX_BRUSHES};
use crate::pmove::{pmove, MoveContext, PlayerMove};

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
    sweep_model(map, 0, Vec3::ZERO, 0, start, mins, maxs, end)
}

/// Sweep a box against a translated BSP model. The hit identity is local
/// to the caller: edict on the server, brush model number during replay.
#[allow(clippy::too_many_arguments)]
pub fn sweep_model(
    map: &Map,
    model: usize,
    origin: Vec3,
    entity: usize,
    start: Vec3,
    mins: Vec3,
    maxs: Vec3,
    end: Vec3,
) -> Trace {
    let Some(model) = map.models.get(model) else {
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
    let mut root = model.headnodes[h];
    if root < 0 {
        h = 0;
        root = model.headnodes[0];
    }
    if root < 0 {
        return free_trace(end);
    }
    let offset = Vec3::from(HULL_CLIP[h][0]) - mins + origin;
    clip_to_hull(
        &map.planes,
        &map.clipnodes,
        root,
        offset,
        start,
        end,
        root,
        entity,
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

/// Player hull (Quake `hull 1`), from [`HULL_CLIP`].
const HULL_MINS: Vec3 = Vec3::new(-16.0, -16.0, -24.0);
const HULL_MAXS: Vec3 = Vec3::new(16.0, 16.0, 32.0);
/// Standing eye height above the feet (QC `view_ofs.z`); prediction stores
/// feet and reports the eye. `shortcut: a ducked player's view_ofs differs`,
/// but the Cmd contract carries no duck state.
/// Shared with `crate::predict`.
pub(crate) const VIEW_OFS: f32 = 22.0;

pub(crate) struct ReplayWorld<'a> {
    pub map: &'a Map,
    pub brushes: [BrushState; MAX_BRUSHES],
}

impl MoveContext for ReplayWorld<'_> {
    fn trace(&self, start: Vec3, end: Vec3) -> Trace {
        self.sweep(start, end, HULL_MINS, HULL_MAXS, 0)
    }

    fn edge_trace(&self, start: Vec3, end: Vec3) -> Trace {
        self.sweep(start, end, Vec3::ZERO, Vec3::ZERO, 0)
    }

    fn can_stand(&self, _: usize) -> bool {
        // Only solid BSP models are included in the ACK.
        true
    }

    fn contact(&mut self, _: &Trace, _: bool) {
        // QuakeC triggers and impact events are authoritative only.
    }
}

impl ReplayWorld<'_> {
    fn sweep(&self, start: Vec3, end: Vec3, mins: Vec3, maxs: Vec3, skip: u32) -> Trace {
        let mut best = move_world(self.map, start, mins, maxs, end);
        for b in &self.brushes {
            if b.model == 0 || best.allsolid {
                break;
            }
            if b.model == skip {
                continue;
            }
            let id = b.model as usize;
            let tr = sweep_model(self.map, id, b.origin.into(), id, start, mins, maxs, end);
            if tr.startsolid || tr.fraction < best.fraction {
                let solid = best.startsolid;
                best = tr;
                best.startsolid |= solid;
            }
        }
        best
    }

    pub fn step(&mut self, player: &mut PlayerMove, cmd: &Cmd, dt: f32) {
        pmove(self, player, cmd, dt, 800.0);
        // Like SV_Physics: player first, then pushers in edict order.
        for i in 0..MAX_BRUSHES {
            let b = self.brushes[i];
            if b.model == 0 {
                break;
            }
            let time = dt.min(b.move_time);
            let delta = Vec3::from(b.velocity) * time;
            if delta == Vec3::ZERO {
                continue;
            }
            let next = Vec3::from(b.origin) + delta;
            self.brushes[i].origin = next.to_array();
            let id = b.model as usize;
            let pos = player.origin;
            if player.ground == Some(id)
                || sweep_model(self.map, id, next, id, pos, HULL_MINS, HULL_MAXS, pos).startsolid
            {
                // Temporarily exclude the pusher itself during the carry.
                let end = self
                    .sweep(pos, pos + delta, HULL_MINS, HULL_MAXS, b.model)
                    .end;
                if self.trace(end, end).startsolid {
                    self.brushes[i] = b;
                    continue;
                }
                player.origin = end;
            }
            self.brushes[i].move_time -= time;
        }
    }
}

/// SV_WallFriction's velocity shave, shared verbatim by the server and the
/// prediction so the two cannot drift. `view_yaw_deg` is the player's
/// `v_angle.y`. Returns `None` when the wall faces away (`d >= 0` in id
/// Software's sv_user.c), meaning no shave.
pub fn wall_friction_velocity(velocity: Vec3, normal: Vec3, view_yaw_deg: f32) -> Option<Vec3> {
    let yaw = view_yaw_deg * core::f32::consts::PI / 180.0;
    let forward = Vec3::new(yaw.cos(), yaw.sin(), 0.0);
    let mut d = normal.dot(forward);
    d += 0.5;
    if d >= 0.0 {
        return None;
    }
    let side = velocity - normal * velocity.dot(normal);
    let mut vel = velocity;
    vel.x = side.x * (1.0 + d);
    vel.y = side.y * (1.0 + d);
    Some(vel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsp::{Model, Node, Plane, CONTENTS_EMPTY, CONTENTS_SOLID};
    use crate::game::PlayerState;
    use crate::predict::{Prediction, MAX_PENDING};

    fn step_player(
        map: &Map,
        origin: &mut Vec3,
        velocity: &mut Vec3,
        grounded: &mut bool,
        cmd: &Cmd,
        dt: f32,
    ) {
        let mut player = PlayerMove {
            origin: *origin,
            velocity: *velocity,
            ground: grounded.then_some(0),
        };
        ReplayWorld {
            map,
            brushes: Default::default(),
        }
        .step(&mut player, cmd, dt);
        *origin = player.origin;
        *velocity = player.velocity;
        *grounded = player.ground.is_some();
    }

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

    #[test]
    fn replay_lands_rides_stops_and_leaves_a_moving_brush() {
        let mut map = room_map();
        let root = box6(
            &mut map.planes,
            &mut map.clipnodes,
            [96., 96., 32.],
            [160., 160., 80.],
            CONTENTS_SOLID,
            CONTENTS_EMPTY,
        );
        let mut lift = map.models[0].clone();
        lift.headnodes[1] = root;
        map.models.push(lift);
        let mut world = ReplayWorld {
            map: &map,
            brushes: Default::default(),
        };
        world.brushes[0] = BrushState {
            model: 1,
            velocity: [100., 0., 50.],
            move_time: 0.025,
            ..Default::default()
        };
        let mut player = PlayerMove {
            origin: Vec3::new(128., 128., 81.),
            velocity: -Vec3::Z * 100.,
            ground: None,
        };
        for _ in 0..3 {
            world.step(&mut player, &walk(0., false), 0.016);
            assert_eq!(player.ground, Some(1));
        }
        assert!((player.origin - Vec3::new(130.5, 128., 81.28125)).length() < 0.001);
        world.brushes[0].move_time = 1.;
        world.step(&mut player, &walk(0., true), 0.016);
        assert_eq!(player.ground, None);
        assert!((player.origin.x - 130.5).abs() < 0.001);
        assert!(player.origin.z > 85.0);

        // Walking across the edge must also stop carrying without a jump.
        player.origin = Vec3::new(164., 128., 82.08125);
        player.velocity = Vec3::X * 320.;
        player.ground = Some(1);
        world.step(&mut player, &walk(1., false), 0.016);
        world.step(&mut player, &walk(1., false), 0.016);
        assert_eq!(player.ground, None);
        let x = player.origin.x;
        world.step(&mut player, &walk(1., false), 0.016);
        assert!((player.origin.x - x - 5.12).abs() < 0.001);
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

    use deerpunk_engine_common::network::{UserCmd, AXIS_FORWARD, AXIS_SIDE, BUTTON_JUMP};

    /// Encode a timed cmd the way the engine stores it.
    fn timed(cmd: &Cmd, dt: f32) -> UserCmd {
        let mut uc = UserCmd::default();
        uc.yaw = cmd.angles[1];
        uc.pitch = cmd.angles[0];
        uc.axes[AXIS_FORWARD] = cmd.forward;
        uc.axes[AXIS_SIDE] = cmd.right;
        if cmd.jump {
            uc.buttons |= BUTTON_JUMP;
        }
        if cmd.paused {
            uc.buttons |= 1 << 12; // QUAKE_PAUSED bit in game.rs
        }
        uc.duration_us = (dt * 1e6).round() as u32;
        uc
    }

    /// Fake engine cmd store: sequences `first..` map onto `cmds`.
    struct History {
        first: u32,
        cmds: Vec<Option<UserCmd>>,
    }

    impl History {
        fn timed(first: u32, dts: &[f32], cmd: &Cmd) -> Self {
            History {
                first,
                cmds: dts.iter().map(|dt| Some(timed(cmd, *dt))).collect(),
            }
        }

        fn lookup(&self, seq: u32) -> Option<UserCmd> {
            self.cmds
                .get(seq.wrapping_sub(self.first) as usize)
                .and_then(|uc| uc.clone())
        }
    }

    /// Numeric baseline: step the same cmds from `state` without prediction,
    /// yielding the full authoritative state the server would report.
    fn replay(map: &Map, state: &PlayerState, steps: &[(&Cmd, f32)]) -> PlayerState {
        let mut out = state.clone();
        let mut origin = Vec3::from(state.eye) - Vec3::Z * VIEW_OFS;
        let mut velocity = Vec3::from(state.velocity);
        let mut grounded = state.grounded;
        for (cmd, dt) in steps {
            step_player(map, &mut origin, &mut velocity, &mut grounded, cmd, *dt);
        }
        out.eye = (origin + Vec3::Z * VIEW_OFS).to_array();
        out.velocity = velocity.to_array();
        out.grounded = grounded;
        out
    }

    fn run(map: &Map, p: &mut Prediction, state: &PlayerState, h: &History, out: u32) -> [f32; 3] {
        p.update(map, state, out, |seq| h.lookup(seq))
    }

    #[test]
    fn replay_matches_baseline_and_does_not_double_move_after_ack() {
        let map = room_map();
        let mut p = Prediction::default();
        let mut state = standing("test", [256., 256., 24.], 0);
        let cmd = walk(1., false);
        let h = History::timed(1, &[0.016; 5], &cmd);
        // Only seq 1 in flight moves exactly that one step.
        let one = run(&map, &mut p, &state, &h, 2);
        assert_eq!(one, replay(&map, &state, &[(&cmd, 0.016)]).eye);
        // A longer unacked window replays the whole stored history.
        let four = run(&map, &mut p, &state, &h, 5);
        assert_eq!(four, replay(&map, &state, &[(&cmd, 0.016); 4]).eye);
        // The ack for seq 2 arrives with its own state; replaying
        // 3..=4 from the new baseline lands in the same place (no
        // double movement).
        let at2 = replay(&map, &state, &[(&cmd, 0.016); 2]);
        state.ack = 2;
        state.eye = at2.eye;
        state.velocity = at2.velocity;
        state.grounded = at2.grounded;
        assert_eq!(run(&map, &mut p, &state, &h, 5), four);
    }

    #[test]
    fn delayed_ack_replays_from_the_new_baseline() {
        let map = room_map();
        let mut p = Prediction::default();
        let mut state = standing("test", [256., 256., 24.], 0);
        let cmd = walk(1., false);
        let h = History::timed(1, &[0.016; 6], &cmd);
        // Three frames in flight; the server then acks only seq 1 (delayed).
        run(&map, &mut p, &state, &h, 4);
        let origin_state = state.clone();
        let at1 = replay(&map, &state, &[(&cmd, 0.016)]);
        state.ack = 1;
        state.eye = at1.eye;
        state.velocity = at1.velocity;
        state.grounded = at1.grounded;
        // Baseline (seq 1) plus the still-unacked seqs 2..=5.
        let eye = run(&map, &mut p, &state, &h, 6);
        assert_eq!(eye, replay(&map, &origin_state, &[(&cmd, 0.016); 5]).eye);
    }

    #[test]
    fn delayed_moving_ack_after_a_tap_does_not_restart_movement() {
        let map = room_map();
        let start = standing("test", [256., 256., 24.], 0);
        let tap = walk(1., false);
        let released = walk(0., false);
        let mut moving = replay(&map, &start, &[(&tap, 0.016)]);
        moving.ack = 1;
        assert!(moving.velocity[0] > 0.);
        let mut prediction = Prediction::default();
        let lookup = |seq| Some(timed(if seq == 1 { &tap } else { &released }, 0.016));
        let stopped = prediction.update(&map, &start, 14, lookup);
        assert!(stopped[0] > moving.eye[0]);
        assert_eq!(prediction.update(&map, &start, 15, lookup), stopped);
        // The first ACK still has forward speed. Replay must include every
        // neutral command since release, including the new frame.
        assert_eq!(prediction.update(&map, &moving, 16, lookup), stopped);
        assert_eq!(prediction.update(&map, &moving, 17, lookup), stopped);
    }

    #[test]
    fn stale_snapshot_is_ignored() {
        let map = room_map();
        let mut p = Prediction::default();
        let state = standing("test", [256., 256., 24.], 0);
        let cmd = walk(1., false);
        let h = History::timed(1, &[0.016; 3], &cmd);
        let eye = run(&map, &mut p, &state, &h, 4);
        // An older ack rewinding the baseline must not move the camera back.
        let mut old = state.clone();
        old.ack = u32::MAX; // wraps to older than the recorded ack 0
        assert_eq!(run(&map, &mut p, &old, &h, 4), eye);
    }

    #[test]
    fn dead_intermission_and_paused_cmds_predict_nothing() {
        let map = room_map();
        let mut p = Prediction::default();
        let mut state = standing("test", [256., 256., 24.], 0);
        let cmd = walk(1., false);
        let h = History::timed(1, &[0.016; 4], &cmd);
        let mut dead = state.clone();
        dead.health = 0.0;
        assert_eq!(run(&map, &mut p, &dead, &h, 5), dead.eye);
        let mut inter = state.clone();
        inter.intermission = true;
        assert_eq!(run(&map, &mut p, &inter, &h, 5), inter.eye);
        // Paused cmds are stored but stepped nowhere.
        let mut paused = cmd.clone();
        paused.paused = true;
        let hp = History::timed(1, &[0.016; 4], &paused);
        assert_eq!(run(&map, &mut p, &state, &hp, 5), state.eye);
    }

    #[test]
    fn lag_spike_freezes_instead_of_replaying_garbage() {
        let map = room_map();
        let mut p = Prediction::default();
        let state = standing("test", [256., 256., 24.], 0);
        let cmd = walk(1., false);
        let h = History::timed(1, &[0.016; MAX_PENDING], &cmd);
        // A full ring of pending cmds is still replayed...
        let full = run(&map, &mut p, &state, &h, MAX_PENDING as u32 + 1);
        assert_eq!(
            full,
            replay(&map, &state, &[(&cmd, 0.016); MAX_PENDING]).eye
        );
        // ...but beyond the ring with no baseline yet, stay at the
        // authoritative eye rather than replaying a truncated history.
        let mut cold = Prediction::default();
        assert_eq!(
            run(&map, &mut cold, &state, &h, MAX_PENDING as u32 + 2),
            state.eye
        );
    }

    /// Dry wall slide into the east wall (yaw 0), grounded. Hand-derived from
    /// the server's sv_user.c sequence: ground friction with control==speed
    /// scales y by 1 - dt*FRICTION = 0.936 (accelerate adds nothing to y),
    /// fly_move's clip_velocity strips the x component against the wall
    /// normal (-1,0,0), then SV_WallFriction multiplies the tangential y by
    /// (1 + normal·forward + 0.5) = 0.5. The client used to skip that last
    /// shave, so prediction drifted from the server and jittered on resync.
    #[test]
    fn wall_slide_shaves_tangential_velocity_like_the_server() {
        let map = room_map();
        let mut origin = Vec3::new(494.0, 128.0, 24.0);
        let mut velocity = Vec3::new(300.0, 120.0, 0.0);
        let mut grounded = true;
        let dt = 0.016;

        step_player(
            &map,
            &mut origin,
            &mut velocity,
            &mut grounded,
            &walk(1.0, false),
            dt,
        );

        assert!(
            (velocity.y - 120.0 * 0.936 * 0.5).abs() < 0.01,
            "tangential y not shaved by SV_WallFriction: {velocity:?}"
        );
        assert!(
            velocity.x.abs() < 0.01,
            "normal x not clipped: {velocity:?}"
        );
        assert!(origin.x <= 496.0 + 0.001, "clipped into wall: {origin:?}");
    }

    #[test]
    fn wall_contact_does_not_raise_the_camera() {
        let map = room_map();
        let mut p = Prediction::default();
        let state = standing("test", [495., 128., 24.], 0);
        let cmd = walk(1., false);
        let h = History::timed(1, &[0.05], &cmd);
        let eye = run(&map, &mut p, &state, &h, 2);
        assert!(
            eye[0] <= 496. && (eye[2] - state.eye[2]).abs() < 0.1,
            "{eye:?}"
        );
    }

    #[test]
    fn falls_to_floor_without_crossing_it() {
        let map = room_map();
        let mut p = Prediction::default();
        let state = standing("test", [256., 256., 100.], 0);
        let idle = Cmd::default();
        let h = History::timed(1, &[0.05; 12], &idle);
        let eye = run(&map, &mut p, &state, &h, 13);
        assert!((eye[2] - 46.).abs() < 0.1, "{eye:?}");
        assert_eq!(eye, replay(&map, &state, &[(&idle, 0.05); 12]).eye);
    }
}
