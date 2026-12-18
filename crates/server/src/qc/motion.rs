//! Engine-side motion and collision for the QuakeC runtime.
//!
//! Owns the physics slice of the server: player movement (input steering,
//! friction/acceleration, jump, swim), monster/projectile/door movers
//! (`toss`/`step`/`push` movetypes), the BSP hull tracer, and the touch /
//! blocked callbacks.  Think dispatch and `PreThink`/`PostThink` belong to
//! `simulation`.
//!
//! Everything here is a faithful port of id Software's server physics
//! (`sv_move.c`, `sv_phys.c`, `sv_user.c`): `bsp::sv_move` is `SV_Move`,
//! `move_physics` is `SV_Physics_*`, `step_ai` is the monster walk
//! primitives (`SV_movestep`, `SV_StepDirection`, ...).
//!
//! Touch/blocked callbacks are deferred through a module-level mailbox:
//! move code cannot re-enter the VM (the VM owns the borrow), so it records
//! `(field, self, other)` events and `Runtime::drain_pending` replays them
//! via `Runtime::callback` at safe points.  `simulation` must drain after
//! every think/invoke it runs (a monster `walkmove` during a think also
//! fires triggers).

use std::num::NonZeroU64;

use super::types::Value;
use glam::Vec3;

use quake_common::bsp::Map;
use quake_common::game::Cmd;

mod bsp;
mod move_physics;
mod step_ai;

#[cfg(test)]
mod ride_tests;
#[cfg(test)]
mod testmap;

use bsp::{Trace, TraceWorld};
use move_physics::Phys;

use super::{Host, Runtime};

/// The single player entity id (matches the host's entity numbering).
const PLAYER: usize = 1;
/// Swim-up speed for the jump key in water (id1 `cl_upspeed`).
const UP_SPEED: f32 = 200.0;
/// Idle sink speed in water (id1 `SV_WaterMove`).
const DRIFT_DOWN: f32 = 60.0;
/// Scales the normalized -1..1 cmd axes to Quake's wish speed (`sv_maxspeed`).
const MOVE_SCALE: f32 = 320.0;

use move_physics::{
    FL_ONGROUND, FL_WATERJUMP, MOVETYPE_BOUNCE, MOVETYPE_FLY, MOVETYPE_FLYMISSILE, MOVETYPE_NOCLIP,
    MOVETYPE_NONE, MOVETYPE_PUSH, MOVETYPE_STEP, MOVETYPE_TOSS, MOVETYPE_WALK, SV_ACCELERATE,
    SV_FRICTION, SV_MAXSPEED,
};

/// A deferred touch/blocked callback (see module docs).
#[derive(Clone, Copy, Debug)]
enum Pending {
    Touch(usize, usize),
    Blocked(usize, usize),
}

thread_local! {
    static PENDING: std::cell::RefCell<Vec<Pending>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn pending_push(ev: Pending) {
    PENDING.with(|q| q.borrow_mut().push(ev));
}

// ---------------------------------------------------------------------------
// Host as a trace/physics world
// ---------------------------------------------------------------------------

impl TraceWorld for Host {
    fn map(&self) -> &Map {
        self.map
            .as_ref()
            .expect("motion trace requires a loaded map")
    }
    fn len(&self) -> usize {
        Host::len(self)
    }
    fn alive(&self, id: usize) -> bool {
        Host::alive(self, id)
    }
    fn origin(&self, id: usize) -> Vec3 {
        Host::v(self, id, "origin")
    }
    fn mins(&self, id: usize) -> Vec3 {
        Host::v(self, id, "mins")
    }
    fn maxs(&self, id: usize) -> Vec3 {
        Host::v(self, id, "maxs")
    }
    fn solid(&self, id: usize) -> i32 {
        Host::f(self, id, "solid") as i32
    }
    fn owner(&self, id: usize) -> usize {
        Host::ent(self, id, "owner")
    }
    fn brush_model(&self, id: usize) -> Option<usize> {
        // Quake brush entities carry `model "*N"`; `*N` indexes `Map::models`.
        let name = self.string_field(id, "model");
        let n = name.strip_prefix('*')?.parse::<usize>().ok()?;
        let len = self.map.as_ref()?.models.len();
        (n < len).then_some(n)
    }
}

impl Phys for Host {
    fn set_num(&mut self, id: usize, key: &str, v: f32) {
        Host::set(self, id, key, Value::Float(v));
    }
    fn num(&self, id: usize, key: &str) -> f32 {
        Host::f(self, id, key)
    }
    fn vec(&self, id: usize, key: &str) -> Vec3 {
        Host::v(self, id, key)
    }
    fn set_vec(&mut self, id: usize, key: &str, v: Vec3) {
        Host::set(self, id, key, Value::Vector(v));
    }
    fn set_ent(&mut self, id: usize, key: &str, v: usize) {
        Host::set(self, id, key, Value::Entity(NonZeroU64::new(v as u64)));
    }
    fn ent_num(&self, id: usize, key: &str) -> usize {
        Host::ent(self, id, key)
    }
    fn has_fn(&self, id: usize, key: &str) -> bool {
        matches!(Host::val(self, id, key), Value::Function(f) if f.0 != 0)
    }
    fn time(&self) -> f32 {
        self.time
    }
    fn random01(&mut self) -> f32 {
        // Deterministic per frame; the vm's own `random` builtin is separate.
        let x =
            (self.time.to_bits() as u64 ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(6364136223846793005);
        ((x >> 33) as u32 >> 8) as f32 / (1u32 << 24) as f32
    }
    fn sound(&mut self, name: &str, origin: Vec3, volume: f32, attenuation: f32) {
        self.sounds.push(quake_common::game::Sound {
            name: name.to_string(),
            origin: origin.to_array(),
            volume,
            attenuation,
            entity: 0,
            channel: 0,
        });
    }
    fn touch(&mut self, a: usize, b: usize) {
        pending_push(Pending::Touch(a, b));
    }
    fn blocked(&mut self, pusher: usize, blocker: usize) {
        pending_push(Pending::Blocked(pusher, blocker));
    }
}

// ---------------------------------------------------------------------------
// Host methods consumed by the builtins
// ---------------------------------------------------------------------------

impl Host {
    /// `traceline`/`tracebox` core: `SV_Move` against world hulls and
    /// entities.  `ignore` is the passed entity (its owner is skipped too);
    /// `nomonsters` clips only against `SOLID_BSP`.
    pub(super) fn trace(
        &self,
        start: Vec3,
        end: Vec3,
        mins: Vec3,
        maxs: Vec3,
        ignore: usize,
        nomonsters: bool,
    ) -> Trace {
        bsp::sv_move(self, start, mins, maxs, end, nomonsters, ignore)
    }

    /// `pointcontents`: world hull-0 contents at a point, with current
    /// contents treated as water like the vanilla `SV_PointContents`.
    pub(super) fn contents(&self, p: Vec3) -> i32 {
        let cont = move_physics::point_contents(self, p);
        if (-11..=-7).contains(&cont) {
            quake_common::bsp::CONTENTS_WATER
        } else {
            cont
        }
    }

    /// `walkmove`: move the entity `dist` units in `yaw` direction.
    pub(super) fn walkmove(&mut self, id: usize, yaw: f32, dist: f32) -> bool {
        let flags = Host::f(self, id, "flags") as i32;
        if flags & (move_physics::FL_ONGROUND | move_physics::FL_FLY | move_physics::FL_SWIM) == 0 {
            return false;
        }
        let r = yaw * std::f32::consts::PI / 180.0;
        step_ai::movestep(
            self,
            id,
            Vec3::new(r.cos() * dist, r.sin() * dist, 0.0),
            true,
        )
    }

    /// `droptofloor`: drop up to 256 units to the floor.
    pub(super) fn droptofloor(&mut self, id: usize) -> bool {
        let start = Host::v(self, id, "origin");
        let mut end = start;
        end.z -= 256.0;
        let tr = bsp::sv_move(
            self,
            start,
            Host::v(self, id, "mins"),
            Host::v(self, id, "maxs"),
            end,
            false,
            id,
        );
        if tr.fraction == 1.0 || tr.allsolid {
            return false;
        }
        Host::set(self, id, "origin", Value::Vector(tr.end));
        move_physics::link(self, id, false);
        Host::set(
            self,
            id,
            "flags",
            Value::Float((Host::f(self, id, "flags") as i32 | FL_ONGROUND) as f32),
        );
        Host::set(
            self,
            id,
            "groundentity",
            Value::Entity(NonZeroU64::new(tr.entity as u64)),
        );
        true
    }

    /// `checkbottom`: is the entity standing on something?
    pub(super) fn checkbottom(&mut self, id: usize) -> bool {
        step_ai::check_bottom(self, id)
    }

    /// `movetogoal` core: walk toward `goalentity` up to `dist` units.
    pub(super) fn movetogoal(&mut self, id: usize, dist: f32) -> bool {
        step_ai::movetogoal(self, id, dist)
    }

    /// One discrete step in `yaw`/`dist` (uses `ideal_yaw`).
    pub(super) fn stepdirection(&mut self, id: usize, yaw: f32, dist: f32) -> bool {
        step_ai::stepdirection(self, id, yaw, dist)
    }

    /// Approximate "reached the goal" test on the abs boxes.
    pub(super) fn close_enough(&self, ent: usize, goal: usize, dist: f32) -> bool {
        step_ai::close_enough(self, ent, goal, dist)
    }

    /// Recompute `absmin`/`absmax` and optionally fire trigger touches
    /// (engine `SV_LinkEdict`), for use after `setorigin`-style moves.
    pub(super) fn relink(&mut self, id: usize, touch: bool) {
        move_physics::link(self, id, touch);
    }
}

// ---------------------------------------------------------------------------
// Per-frame physics driver
// ---------------------------------------------------------------------------

impl Runtime {
    /// Replays queued touch/blocked callbacks.  `simulation` calls this after
    /// every think it runs; `physics` drains around its own work.
    pub(crate) fn drain_pending(&mut self) -> anyhow::Result<()> {
        let events = PENDING.with(|q| std::mem::take(&mut *q.borrow_mut()));
        for ev in events {
            match ev {
                Pending::Touch(a, b) => self.callback("touch", a, b)?,
                Pending::Blocked(p, b) => self.callback("blocked", p, b)?,
            }
        }
        Ok(())
    }

    /// Capture collision geometry at the same instant as the player's ACK.
    /// Render replicas are interpolated in the past and cannot serve as hulls.
    pub(super) fn prediction_brushes(&self, frame: &mut quake_common::game::PlayerState) {
        use quake_common::game::{BrushState, MAX_BRUSHES};

        let host = &self.host;
        let origin = host.origin(PLAYER);
        let ground = if frame.grounded {
            host.ent(PLAYER, "groundentity")
        } else {
            0
        };
        // Cover a quarter second at full run speed, plus the player hull.
        const RANGE: f32 = 112.0;
        let mut nearest = [(f32::INFINITY, 0usize); MAX_BRUSHES];
        for id in 2..host.len() {
            if !host.alive(id) || host.solid(id) != move_physics::SOLID_BSP {
                continue;
            }
            let relative = origin - host.origin(id);
            let gap = (host.mins(id) - relative)
                .max(relative - host.maxs(id))
                .max(Vec3::ZERO);
            // Never evict the actual support, even in a cluster of doors.
            let distance = if id == ground {
                -1.0
            } else {
                gap.length_squared()
            };
            if distance > RANGE * RANGE || distance >= nearest[MAX_BRUSHES - 1].0 {
                continue;
            }
            let index = nearest.partition_point(|&(d, _)| d <= distance);
            nearest[index..].rotate_right(1);
            nearest[index] = (distance, id);
        }
        // Pushers run in edict order, not proximity order.
        nearest.sort_unstable_by_key(|&(_, id)| id);
        let brushes = nearest.into_iter().filter_map(|(_, id)| {
            if id == 0 {
                return None;
            }
            host.brush_model(id).map(|model| (id, model as u32))
        });
        for (out, (id, model)) in frame.brushes.iter_mut().zip(brushes) {
            if id == ground {
                frame.ground_model = model;
            }
            let remaining = host.f(id, "nextthink") - host.f(id, "ltime");
            let velocity = if host.f(id, "movetype") as i32 == MOVETYPE_PUSH {
                host.v(id, "velocity")
            } else {
                Vec3::ZERO
            };
            *out = BrushState {
                model,
                origin: host.origin(id).to_array(),
                velocity: velocity.to_array(),
                move_time: if remaining > 0.0 { remaining } else { f32::MAX },
            };
        }
    }

    /// One server physics tick: mirrors `SV_Physics` (motion part).  Runs the
    /// player first (id 1), then entity movers in id order; calls touch and
    /// blocked callbacks; advances `time`.
    pub(crate) fn physics(&mut self, cmd: &Cmd, dt: f32) -> anyhow::Result<()> {
        if self.host.map.is_none() {
            return Ok(());
        }
        self.drain_pending()?;

        // Iterate by id; `len` may grow when a callback spawns entities.
        let mut i = 1usize;
        while i <= self.host.len() {
            if !self.host.alive(i) {
                i += 1;
                continue;
            }
            let mt = self.host.f(i, "movetype") as i32;
            if i == PLAYER {
                self.player_physics(cmd, dt)?;
                self.host.relink(PLAYER, true);
            } else {
                match mt {
                    MOVETYPE_PUSH => {
                        let next = self.host.f(i, "nextthink");
                        // Only crossing a future deadline fires think. A negative
                        // wait puts nextthink in the past even when it is positive.
                        let old = self.host.f(i, "ltime");
                        let step = if next > old { (next - old).min(dt) } else { dt };
                        move_physics::pusher_physics(&mut self.host, i, step);
                        if next > old && self.host.f(i, "ltime") >= next {
                            self.host.set(i, "nextthink", Value::Float(0.0));
                            self.callback("think", i, 0)?;
                        }
                    }
                    MOVETYPE_NONE => (),
                    MOVETYPE_NOCLIP => move_physics::noclip_physics(&mut self.host, i, dt),
                    MOVETYPE_STEP => move_physics::step_physics(&mut self.host, i, dt),
                    MOVETYPE_TOSS | MOVETYPE_BOUNCE | MOVETYPE_FLY | MOVETYPE_FLYMISSILE => {
                        move_physics::toss_physics(&mut self.host, i, dt)
                    }
                    other => anyhow::bail!("physics: bad movetype {other}"),
                };
            }
            self.drain_pending()?;
            i += 1;
        }
        self.drain_pending()?;

        self.host.time += dt;
        self.host.put("time", Value::Float(self.host.time));
        Ok(())
    }

    fn player_physics(&mut self, cmd: &Cmd, dt: f32) -> anyhow::Result<()> {
        let mt = self.host.f(PLAYER, "movetype") as i32;
        if mt == MOVETYPE_NONE {
            return Ok(());
        }
        move_physics::check_velocity(&mut self.host, PLAYER);
        match mt {
            MOVETYPE_WALK => {
                let inwater = move_physics::check_water(&mut self.host, PLAYER);
                let jumps = self.host.f(PLAYER, "flags") as i32 & FL_WATERJUMP;
                move_physics::check_stuck(&mut self.host, PLAYER);
                let alive = self.host.f(PLAYER, "health") > 0.0;
                if !inwater && jumps == 0 && alive {
                    move_physics::player_move(&mut self.host, PLAYER, cmd, dt);
                } else {
                    if jumps != 0 {
                        let dir = self.host.v(PLAYER, "movedir");
                        self.host
                            .set_vec(PLAYER, "velocity", Vec3::new(dir.x, dir.y, 0.0));
                    } else if !inwater {
                        move_physics::add_gravity(&mut self.host, PLAYER, dt);
                    } else if alive {
                        let (sy, cy) = cmd.angles[1].to_radians().sin_cos();
                        self.water_move(cmd, Vec3::new(cy, sy, 0.0), Vec3::new(sy, -cy, 0.0), dt)?;
                    }
                    move_physics::walk_move(&mut self.host, PLAYER, dt);
                }
            }
            MOVETYPE_TOSS | MOVETYPE_BOUNCE => {
                move_physics::toss_physics(&mut self.host, PLAYER, dt);
            }
            MOVETYPE_FLY => {
                let _ = move_physics::fly_move(&mut self.host, PLAYER, dt, &mut None);
            }
            MOVETYPE_NOCLIP => {
                move_physics::noclip_physics(&mut self.host, PLAYER, dt);
            }
            other => anyhow::bail!("physics: bad player movetype {other}"),
        }
        Ok(())
    }

    /// `SV_WaterMove`.
    fn water_move(&mut self, cmd: &Cmd, forward: Vec3, right: Vec3, dt: f32) -> anyhow::Result<()> {
        let mut wishvel = forward * (cmd.forward * MOVE_SCALE) + right * (cmd.right * MOVE_SCALE);
        let upmove = if cmd.jump { UP_SPEED } else { 0.0 };
        if cmd.forward == 0.0 && cmd.right == 0.0 && !cmd.jump {
            wishvel.z -= DRIFT_DOWN; // drift toward the bottom
        } else {
            wishvel.z += upmove;
        }
        let mut wishspeed = wishvel.length();
        if wishspeed > SV_MAXSPEED {
            wishvel *= SV_MAXSPEED / wishspeed;
            wishspeed = SV_MAXSPEED;
        }
        wishspeed *= 0.7;

        // water friction
        let vel = self.host.v(PLAYER, "velocity");
        let speed = vel.length();
        let newspeed = if speed > 0.0 {
            (speed - dt * speed * SV_FRICTION).max(0.0)
        } else {
            0.0
        };
        let k = if speed > 0.0 { newspeed / speed } else { 0.0 };
        self.host.set(PLAYER, "velocity", Value::Vector(vel * k));

        // water acceleration
        if wishspeed > 0.0 {
            let addspeed = wishspeed - newspeed;
            if addspeed > 0.0 {
                let dir = wishvel.normalize_or_zero();
                let accel = (SV_ACCELERATE * wishspeed * dt).min(addspeed);
                let v = self.host.v(PLAYER, "velocity");
                self.host
                    .set(PLAYER, "velocity", Value::Vector(v + dir * accel));
            }
        }
        Ok(())
    }
}

/// QUAKE_ID1=<id1 dir> cargo test -p quake-server wall_slide -- --ignored
#[cfg(test)]
#[test]
#[ignore = "requires the original e1m1 and progs.dat in QUAKE_ID1"]
fn wall_slide_matches_prediction_with_delayed_ack() {
    use deerpunk_engine_common::network::{UserCmd, AXIS_FORWARD, AXIS_SIDE};
    use quake_common::{game::unpack_cmd, predict::Prediction};

    let id1 = std::env::var("QUAKE_ID1").expect("set QUAKE_ID1 to the id1 directory");
    let vfs = quake_common::Vfs::open(std::path::Path::new(&id1)).unwrap();
    let progs = vfs.read("progs.dat").unwrap();
    let bsp = vfs.read("maps/e1m1.bsp").unwrap();
    let palette = vfs.read("gfx/palette.lmp").unwrap();
    let client_map = Map::parse(&bsp, &palette).unwrap();
    let origin = Vec3::new(616.8717, 720.03125, 104.0004);
    for right in [0.0, 1.0, -1.0] {
        let mut rt = Runtime::load(&progs).unwrap();
        rt.start(Map::parse(&bsp, &palette).unwrap(), "e1m1", 0.0)
            .unwrap();
        rt.host.set(PLAYER, "origin", Value::Vector(origin));
        rt.host.set(PLAYER, "velocity", Value::Vector(Vec3::ZERO));
        let mut cmd = UserCmd {
            yaw: -802.26715,
            pitch: 41.94049,
            duration_us: 16_667,
            ..UserCmd::default()
        };
        let dt = cmd.duration_secs();
        let mut states = vec![rt.tick(&unpack_cmd(&cmd), dt).unwrap()];
        let mut history = Vec::new();
        let mut pred = Prediction::default();
        cmd.axes[AXIS_FORWARD] = 1.0;
        cmd.axes[AXIS_SIDE] = right;
        for seq in 1..=18u32 {
            cmd.sequence = seq;
            history.push(cmd);
            let mut state = rt.tick(&unpack_cmd(&cmd), dt).unwrap();
            state.ack = seq;
            let baseline = &states[seq.saturating_sub(3) as usize];
            let eye = pred.update(&client_map, baseline, seq + 1, |id| {
                history.get(id as usize - 1).copied()
            });
            let drift = Vec3::from(eye).distance(Vec3::from(state.eye));
            assert!(
                drift < 0.01,
                "side={right} seq={seq}: {eye:?} vs {:?}",
                state.eye
            );
            states.push(state);
        }
        let feet = rt.host.v(PLAYER, "origin");
        assert!((feet.x - origin.x).abs() > 1.0, "no slide: {feet}");
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires the original e1m1 and progs.dat in QUAKE_ID1"]
fn tap_stays_stopped_when_moving_ack_arrives() {
    use deerpunk_engine_common::network::{UserCmd, AXIS_FORWARD};
    use quake_common::{game::unpack_cmd, predict::Prediction};

    let id1 = std::env::var("QUAKE_ID1").unwrap();
    let vfs = quake_common::Vfs::open(std::path::Path::new(&id1)).unwrap();
    let mut rt = Runtime::load(&vfs.read("progs.dat").unwrap()).unwrap();
    let bsp = vfs.read("maps/e1m1.bsp").unwrap();
    let palette = vfs.read("gfx/palette.lmp").unwrap();
    // Never use the server's post-spawn map as the prediction fixture.
    let client_map = Map::parse(&bsp, &palette).unwrap();
    rt.start(Map::parse(&bsp, &palette).unwrap(), "e1m1", 0.0)
        .unwrap();
    let input = |sequence| {
        let mut cmd = UserCmd {
            sequence,
            duration_us: 16_667,
            yaw: 90.,
            ..Default::default()
        };
        cmd.axes[AXIS_FORWARD] = if sequence == 1 { 1. } else { 0. };
        cmd
    };
    let mut tick = |seq| {
        let cmd = input(seq);
        let mut frame = rt.tick(&unpack_cmd(&cmd), cmd.duration_secs()).unwrap();
        frame.ack = seq;
        frame
    };
    for _ in 0..10 {
        tick(0);
    }
    let start = tick(0);
    let moving = tick(1);
    assert!(moving.velocity[1] > 0.);
    for seq in 2..13 {
        tick(seq);
    }
    let stopped = tick(13);
    assert_eq!(stopped.velocity[1], 0.);
    let mut pred = Prediction::default();
    let before = pred.update(&client_map, &start, 14, |seq| Some(input(seq)));
    let after = pred.update(&client_map, &moving, 15, |seq| Some(input(seq)));
    assert_eq!(before, after);
    assert_eq!(after, stopped.eye);
}
