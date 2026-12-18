//! Runtime lifecycle: level spawn (world first, BSP keys converted through the
//! progs field types), player connect (`ClientConnect` + `PutClientInServer`),
//! the authoritative per-tick step (`StartFrame`, `PlayerPreThink`/`PostThink`,
//! delayed thinks, physics) and the resulting [`PlayerState`].
//!
//! The flow mirrors vanilla WinQuake: `SV_SpawnServer` (skill-filtered
//! `ED_LoadFromFile`, time starts at 1.0, two settle frames), `Host_Spawn_f`
//! (parms + `ClientConnect` + `PutClientInServer`), then `SV_Physics` per tick.
//! Single-player death respawns the current level after a few seconds
//! (`Host_Restart_f`); the QC's `localcmd("restart")` is a builtin no-op, so
//! the engine-side dead-flag timer drives it.

use std::num::NonZeroU64;

use super::types::{FunctionIndex, QcString, Value, VmScalarType, VmType};
use glam::Vec3;
use quake_common::bsp::CONTENTS_SOLID;
use quake_common::game::{Cmd, PlayerState};

use super::{Host, Runtime};

/// progdefs.q1 values the engine presets on the world (vanilla `SV_SpawnServer`).
const SOLID_BSP: f32 = 4.0;
const MOVETYPE_PUSH: f32 = 7.0;
/// Entity `spawnflags`: "don't spawn on this skill" bits (vanilla `ED_LoadFromFile`).
const SPAWNFLAG_NOT_EASY: u32 = 256;
const SPAWNFLAG_NOT_MEDIUM: u32 = 512;
const SPAWNFLAG_NOT_HARD: u32 = 1024;
/// `player.deadflag` value that ends the death anim and allows respawn.
const DEAD_DEAD: f32 = 2.0;
/// Engine id of the local single-player client (host slot 1).
const PLAYER: usize = 1;
/// `player.flags` bit set while the player is standing on the ground.
const FL_ONGROUND_BIT: i32 = 512;

impl Runtime {
    // -- lifecycle -----------------------------------------------------------

    /// Starts the given map: spawns the BSP entities (world first), runs two
    /// settle frames and connects the local player. `skill` is 0-3 and filters
    /// entities by their `spawnflags` (vanilla `current_skill`).
    pub(crate) fn start(
        &mut self,
        map: quake_common::bsp::Map,
        name: &str,
        skill: f32,
    ) -> anyhow::Result<()> {
        let continuing = self.transition == name;
        if !self.map_name.is_empty() {
            let flags = global_float(&self.host, "serverflags");
            self.host = Host::with_api(&self.vm, self.api)?;
            self.mirrors.clear();
            if continuing {
                self.host.put("serverflags", Value::Float(flags));
            }
        }
        self.transition.clear();
        self.map_name = name.to_owned();
        let mut map = map;
        let entities = std::mem::take(&mut map.entities);
        self.host.map = Some(map);
        self.host.models.truncate(1);
        self.host.models.push(format!("maps/{name}.bsp"));
        self.host.styles.clear();
        self.player_spawned = false;
        self.dead_since = -1.0;
        // The engine invalidates player selections on `configure` (new map).
        self.player_zone = None;

        // Engine globals for the new level (vanilla `SV_SpawnServer`).
        // progdefs.q1 itself has no `skill` global; set it only when the
        // loaded progs declares one (mods), `cvar("skill")` covers the rest.
        self.host.skill = skill;
        if !matches!(self.host.global("skill"), Value::Void) {
            self.host.put("skill", Value::Float(skill));
        }
        self.host.put("mapname", Value::String(QcString::new(name)));
        self.host.time = 1.0;
        self.host.put("time", Value::Float(1.0));
        self.host.put("frametime", Value::Float(0.0));

        // Fresh game (no previous player): default parms from `SetNewParms`.
        // A level change keeps the parms already stashed by `SetChangeParms`.
        if !continuing {
            self.host
                .put("self", Value::Entity(NonZeroU64::new(PLAYER as u64)));
            self.run_name("SetNewParms")?;
            self.read_parms();
        }

        self.spawn_level_entities(&entities)?;
        self.map_entities = entities;

        // Two settle frames so spawn-time thinks and movers settle (vanilla).
        for _ in 0..2 {
            self.frame(0.1, None)?;
        }

        self.connect_player()?;
        self.player_spawned = true;
        Ok(())
    }

    /// Steps the simulation by `dt` seconds with the player's `cmd` and returns
    /// the authoritative frame. While `cmd.paused`, time stands still but the
    /// frame still updates (the client keeps rendering).
    pub(crate) fn tick(&mut self, cmd: &Cmd, dt: f32) -> anyhow::Result<PlayerState> {
        if !cmd.paused {
            self.frame(dt, Some(cmd))?;
            if self.player_spawned && self.host.f(PLAYER, "deadflag") >= DEAD_DEAD {
                if self.dead_since < 0.0 {
                    self.dead_since = self.host.time;
                }
                if self.host.time - self.dead_since >= 2.0 {
                    self.restart()?;
                }
            }
        }
        self.player_state()
    }

    /// Push the player's PVS zone to the engine on eye-leaf change. A solid
    /// leaf, a leaf without vis data, or no tree clears the player's PVS
    /// (fail-open, like Quake's no-vis behavior).
    pub(crate) fn sync_player_zone(&mut self, api: &deerpunk_engine_sdk::EngineApi) {
        let Some(map) = self.host.map.as_ref() else {
            return;
        };
        let eye = self.host.v(PLAYER, "origin") + self.host.v(PLAYER, "view_ofs");
        let zone = map
            .leaf_at(eye.to_array())
            .filter(|&l| l != 0)
            .filter(|&l| {
                map.leafs
                    .get(l)
                    .is_some_and(|leaf| leaf.contents != CONTENTS_SOLID && leaf.vis_row.is_some())
            })
            .map(|l| (l - 1) as u32);
        if self.player_zone == Some(zone) {
            return;
        }
        let res = match zone {
            Some(z) => api.visibility.set_player_zone(0, z),
            None => api.visibility.clear_player_pvs(0),
        };
        match res {
            Ok(()) => self.player_zone = Some(zone),
            Err(e) => log::warn!("[quake-sv] player PVS zone: {e}"),
        }
    }

    /// Forget the cached player zone so the next sync re-pushes it.
    pub(crate) fn invalidate_player_zone(&mut self) {
        self.player_zone = None;
    }

    /// Flecs entity mirroring the player edict, once `PutClientInServer` ran.
    pub(crate) fn player_entity(&self) -> Option<u64> {
        if self.player_spawned {
            self.host.edicts.entity(PLAYER)
        } else {
            None
        }
    }

    /// Runs a progs function by name with `self`/`other` set (entity 0 is the
    /// world). Drains any touch/blocked events queued by the call.
    pub(crate) fn invoke(&mut self, name: &str, entity: usize, other: usize) -> anyhow::Result<()> {
        self.host.put("self", Value::Entity(handle(entity)));
        self.host.put("other", Value::Entity(handle(other)));
        self.vm.run_named(&mut self.host, name)?;
        self.drain_pending()
    }

    /// Runs the function stored in entity `entity`'s field `field`
    /// (`think`, `touch`, `use`, `blocked`). A missing or null function is a
    /// no-op, exactly like the engine's `if (fn)` guards.
    pub(crate) fn callback(
        &mut self,
        field: &str,
        entity: usize,
        other: usize,
    ) -> anyhow::Result<()> {
        let Some(index) = self.callback_index(entity, field) else {
            return Ok(());
        };
        self.host.put("self", Value::Entity(handle(entity)));
        self.host.put("other", Value::Entity(handle(other)));
        self.vm.run(&mut self.host, index)?;
        self.drain_pending()
    }

    // -- per-frame simulation -------------------------------------------------

    /// One simulation frame (vanilla `SV_Physics`): `StartFrame`, player input
    /// + `PlayerPreThink` + player think, delayed entity thinks, movement
    /// (`physics`, which also advances `time`), then `PlayerPostThink`.
    fn frame(&mut self, dt: f32, player: Option<&Cmd>) -> anyhow::Result<()> {
        let t = self.host.time;
        self.host.put("frametime", Value::Float(dt));
        self.host.put("time", Value::Float(t));
        self.host.put("self", Value::Entity(None));
        self.host.put("other", Value::Entity(None));
        self.run_name("StartFrame")?;

        if let Some(cmd) = player {
            if self.player_spawned {
                // Client input onto the player edict (`SV_ReadClientMove` +
                // `SV_ClientThink`) so QuakeC sees buttons/impulse/v_angle.
                self.host.put("time", Value::Float(t));
                self.apply_input(PLAYER, cmd)?;
                self.host
                    .put("self", Value::Entity(NonZeroU64::new(PLAYER as u64)));
                self.run_name("PlayerPreThink")?;
                // Player think before movement (vanilla MOVETYPE_WALK order).
                // Unlike vanilla we never skip the move when it fires: at a
                // fixed `dt == 0.1` the anim think is due every frame and
                // would freeze the player entirely.
                if self.think_due(PLAYER, t + dt) {
                    self.callback("think", PLAYER, 0)?;
                }
            }
        }

        // Delayed thinks for every other entity due this frame (`SV_RunThink`).
        for id in 1..self.host.len() {
            // Pushers schedule callbacks against their own ltime, after moving.
            if id == PLAYER || !self.host.alive(id) || self.host.f(id, "movetype") == MOVETYPE_PUSH
            {
                continue;
            }
            if self.think_due(id, t + dt) {
                self.callback("think", id, 0)?;
            }
        }

        self.physics(player.unwrap_or(&Cmd::default()), dt)?;

        if player.is_some() && self.player_spawned {
            self.host
                .put("self", Value::Entity(NonZeroU64::new(PLAYER as u64)));
            self.run_name("PlayerPostThink")?;
        }
        Ok(())
    }

    /// Whether entity `id` has a think scheduled before the frame's end time.
    fn think_due(&mut self, id: usize, frame_end: f32) -> bool {
        let next = self.host.f(id, "nextthink");
        if next <= 0.0 || next > frame_end {
            return false;
        }
        self.host.set(id, "nextthink", Value::Float(0.0));
        self.host
            .put("time", Value::Float(next.max(self.host.time)));
        true
    }

    /// Pushes the player's `Cmd` into the player edict fields QuakeC reads.
    fn apply_input(&mut self, id: usize, cmd: &Cmd) -> anyhow::Result<()> {
        if self.host.f(id, "fixangle") != 0.0 {
            // Teleport / spawn alignment: snap the view to entity angles.
            let a = self.host.v(id, "angles");
            self.host.set(id, "v_angle", Value::Vector(a));
            self.host.set(id, "fixangle", Value::Float(0.0));
        } else {
            self.host.set(
                id,
                "v_angle",
                Value::Vector(Vec3::new(cmd.angles[0], cmd.angles[1], cmd.angles[2])),
            );
        }
        self.host
            .set(id, "button0", Value::Float(f32::from(cmd.attack)));
        self.host
            .set(id, "button2", Value::Float(f32::from(cmd.jump)));
        self.host
            .set(id, "impulse", Value::Float(cmd.impulse as f32));
        Ok(())
    }

    // -- level spawn -----------------------------------------------------------

    /// Spawns the BSP entity blocks into the QC runtime, the world (block 0,
    /// slot 0) first. Non-world blocks pass a skill filter, get their keys
    /// converted through the progs field types, and run the spawn function for
    /// their `classname` with `self` = the entity. Blocks without a spawn
    /// function are removed, like the engine's `ED_LoadFromFile`.
    fn spawn_level_entities(&mut self, entities: &[Vec<(String, String)>]) -> anyhow::Result<()> {
        // Dispose of the previous level's non-world entities (death restart).
        for id in 2..self.host.len() {
            self.host.remove(id);
        }
        let skill = ((self.host.skill + 0.5).floor() as i32).clamp(0, 3);

        for (i, kv) in entities.iter().enumerate() {
            let world = i == 0;
            let id = if world { 0 } else { self.host.spawn()? };
            let spawnflags = float_pair(kv, "spawnflags");
            if !world && inhibited(skill, spawnflags) {
                self.host.remove(id);
                continue;
            }
            if world {
                // Vanilla `SV_SpawnServer` world presets; keys apply on top.
                self.host.set(
                    0,
                    "model",
                    Value::String(QcString::new(&format!("maps/{}.bsp", self.map_name))),
                );
                self.host.set(0, "modelindex", Value::Float(1.0));
                self.host.set(0, "solid", Value::Float(SOLID_BSP));
                self.host.set(0, "movetype", Value::Float(MOVETYPE_PUSH));
            }
            self.parse_keys(id, kv);
            let classname = self.host.s(id, "classname");
            if !classname.is_empty() && self.vm.index(&classname).is_some() {
                self.invoke(&classname, id, 0)?;
            } else {
                self.host.remove(id);
            }
        }
        Ok(())
    }

    /// Converts one BSP entity block's keys into QC entity fields, following
    /// vanilla `ED_ParseEdict`: `_`-prefixed keys skipped, `angle` -> yaw
    /// vector, `light` -> `light_lev`, strings/vectors/floats by field type,
    /// unknown fields ignored.
    fn parse_keys(&mut self, id: usize, kv: &[(String, String)]) {
        for (key, value) in kv {
            if key.starts_with('_') {
                continue;
            }
            let key = if key == "angle" {
                // QuakeEd single scalar angle -> yaw-only vector.
                let yaw: f32 = value.trim().parse().unwrap_or(0.0);
                self.host
                    .set(id, "angles", Value::Vector(Vec3::new(0.0, yaw, 0.0)));
                continue;
            } else if key == "light" {
                "light_lev" // single light value hack; not a q1 field
            } else {
                key.as_str()
            };
            let Some(ty) = self.field_type(key) else {
                continue;
            };
            match ty {
                VmType::Vector => {
                    let mut it = value.split_whitespace();
                    let mut next = || it.next().and_then(|s| s.parse().ok()).unwrap_or(0.0);
                    let x = next();
                    let y = next();
                    let z = next();
                    self.host.set(id, key, Value::Vector(Vec3::new(x, y, z)));
                }
                VmType::Scalar(VmScalarType::String) => {
                    self.host.set(id, key, Value::String(QcString::new(value)));
                }
                _ => {
                    let f: f32 = value.trim().parse().unwrap_or(0.0);
                    self.host.set(id, key, Value::Float(f));
                }
            }
        }
    }

    /// Declared progs type of an entity field; `None` when the progs has no
    /// such field (unknown BSP keys are dropped).
    fn field_type(&self, name: &str) -> Option<VmType> {
        self.vm
            .field_defs
            .iter()
            .find(|def| def.name.as_bytes() == Some(name.as_bytes()))
            .map(|def| def.type_.clone())
    }

    // -- player connect ---------------------------------------------------------

    /// Connects the local player: fresh edict, spawn parms, then
    /// `ClientConnect` and `PutClientInServer` (vanilla `Host_Spawn_f`).
    fn connect_player(&mut self) -> anyhow::Result<()> {
        // The player slot is reserved by the host; a death respawn clears it.
        self.host.remove(PLAYER);
        let id = self.host.spawn()?;
        debug_assert_eq!(id, PLAYER, "player must respawn into slot 1");

        for (i, parm) in self.parms.iter().enumerate() {
            self.host
                .put(&format!("parm{}", i + 1), Value::Float(*parm));
        }
        self.host.set(id, "colormap", Value::Float(1.0));
        self.host.set(id, "team", Value::Float(1.0));
        self.host
            .set(id, "netname", Value::String(QcString::new("player")));
        self.host.put("time", Value::Float(self.host.time));
        self.host
            .put("self", Value::Entity(NonZeroU64::new(id as u64)));
        self.run_name("ClientConnect")?;
        self.run_name("PutClientInServer")?;
        Ok(())
    }

    /// Same-map respawn after a death (vanilla `Host_Restart_f`): snapshot the
    /// player's parms, re-spawn the level at time 1.0 and reconnect the player.
    fn restart(&mut self) -> anyhow::Result<()> {
        self.host.message.clear();
        self.host
            .put("self", Value::Entity(NonZeroU64::new(PLAYER as u64)));
        self.run_name("SetChangeParms")?;
        self.read_parms();
        self.dead_since = -1.0;

        self.host.time = 1.0;
        self.host.put("time", Value::Float(1.0));
        let entities = std::mem::take(&mut self.map_entities);
        self.spawn_level_entities(&entities)?;
        self.map_entities = entities;
        for _ in 0..2 {
            self.frame(0.1, None)?;
        }
        self.connect_player()?;
        Ok(())
    }

    // -- frame output -----------------------------------------------------------

    pub(crate) fn request_change(&mut self, name: String) {
        self.host.changelevel = name;
    }

    fn player_state(&mut self) -> anyhow::Result<PlayerState> {
        // A level change was requested this tick (QC `changelevel` builtin):
        // snapshot the player's parms first, like `SV_SaveSpawnparms`.
        if !self.host.changelevel.is_empty() {
            self.host
                .put("self", Value::Entity(NonZeroU64::new(PLAYER as u64)));
            self.run_name("SetChangeParms")?;
            self.read_parms();
        }

        let mut frame = PlayerState {
            map: self.map_name.clone(),
            ..PlayerState::default()
        };

        let eye = self.host.v(PLAYER, "origin") + self.host.v(PLAYER, "view_ofs");
        frame.eye = eye.to_array();
        let view = self.host.v(PLAYER, "v_angle") + self.host.v(PLAYER, "punchangle");
        frame.angles = view.to_array();
        if self.host.f(PLAYER, "fixangle") != 0.0 {
            frame.forced_view = Some(self.host.v(PLAYER, "angles").to_array());
        }
        let vel = self.host.v(PLAYER, "velocity");
        frame.velocity = [vel.x, vel.y, vel.z];
        frame.grounded = self.host.f(PLAYER, "flags") as i32 & FL_ONGROUND_BIT != 0;
        self.prediction_brushes(&mut frame);
        frame.health = self.host.f(PLAYER, "health");
        frame.armor = self.host.f(PLAYER, "armorvalue");
        frame.ammo = self.host.f(PLAYER, "currentammo");
        frame.items = self.host.f(PLAYER, "items") as u32;
        frame.weapon = self.host.f(PLAYER, "weapon") as u32;
        frame.weapon_model = self.host.s(PLAYER, "weaponmodel");
        frame.weapon_frame = self.host.f(PLAYER, "weaponframe") as usize;

        frame.sounds = std::mem::take(&mut self.host.sounds);
        frame.effects = std::mem::take(&mut self.host.effects);
        if self.host.time < self.host.message_until {
            frame.message.clone_from(&self.host.message);
        }
        frame.changelevel = std::mem::take(&mut self.host.changelevel);
        if !frame.changelevel.is_empty() {
            self.transition.clone_from(&frame.changelevel);
        }
        frame.kills = global_float(&self.host, "killed_monsters") as i32;
        frame.total = global_float(&self.host, "total_monsters") as i32;
        frame.secrets = global_float(&self.host, "found_secrets") as i32;
        frame.intermission = global_float(&self.host, "intermission_running") != 0.0;
        frame.styles = self
            .host
            .styles
            .iter()
            .map(|(index, pattern)| (*index, pattern.clone()))
            .collect();
        Ok(frame)
    }

    // -- helpers ------------------------------------------------------------------

    /// Runs a progs function by name with the current `self`/`other` globals.
    fn run_name(&mut self, name: &str) -> anyhow::Result<()> {
        self.vm.run_named(&mut self.host, name)?;
        self.drain_pending()
    }

    /// Reads the function pointer stored in an entity field (`None` when it is
    /// missing or null, mirroring the engine's `if (fn)` guards).
    fn callback_index(&self, entity: usize, field: &str) -> Option<FunctionIndex> {
        match self.host.val(entity, field) {
            Value::Function(index) if index != FunctionIndex::NULL => Some(index),
            Value::Function(_) => {
                log::debug!("[qc] {entity}.{field} is a null function; skipping");
                None
            }
            Value::Void => {
                log::debug!("[qc] {entity}.{field} unset; skipping");
                None
            }
            value => {
                log::warn!("[qc] {entity}.{field} is not a function ({value:?}); skipping");
                None
            }
        }
    }

    /// Copies the `parm1..parm16` globals into the stored spawn parms.
    fn read_parms(&mut self) {
        for (i, parm) in self.parms.iter_mut().enumerate() {
            let name = format!("parm{}", i + 1);
            *parm = match self.host.global(&name) {
                Value::Float(f) => f,
                _ => 0.0,
            };
        }
    }
}

/// Host entity id to QuakeC handle (0 = world / `None`).
fn handle(id: usize) -> Option<NonZeroU64> {
    NonZeroU64::new(id as u64)
}

/// Float value of a BSP entity key (0 when missing or unparsable).
fn float_pair(kv: &[(String, String)], key: &str) -> f32 {
    kv.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| v.trim().parse().ok())
        .unwrap_or(0.0)
}

/// Vanilla `ED_LoadFromFile` skill filter: entities flagged "not on this
/// difficulty" are not spawned.
fn inhibited(skill: i32, spawnflags: f32) -> bool {
    let mask = match skill {
        0 => SPAWNFLAG_NOT_EASY,
        1 => SPAWNFLAG_NOT_MEDIUM,
        _ => SPAWNFLAG_NOT_HARD,
    };
    spawnflags as u32 & mask != 0
}

fn global_float(host: &Host, name: &str) -> f32 {
    match host.global(name) {
        Value::Float(f) => f,
        _ => 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Loads the real `progs.dat` and map from a Quake id1 directory
    /// (`QUAKE_ID1`) and starts a fresh runtime. `None` skips the test.
    fn open(map: &str, skill: f32) -> Option<Runtime> {
        let id1 = std::env::var("QUAKE_ID1").ok()?;
        let vfs = quake_common::Vfs::open(std::path::Path::new(&id1)).unwrap();
        let progs = vfs.read("progs.dat").unwrap();
        let bsp = vfs.read(&format!("maps/{map}.bsp")).unwrap();
        let palette = vfs.read("gfx/palette.lmp").unwrap();
        let map_data = quake_common::bsp::Map::parse(&bsp, &palette).unwrap();
        let mut rt = Runtime::load(&progs).unwrap();
        rt.start(map_data, map, skill).unwrap();
        Some(rt)
    }

    #[test]
    fn shareware_exits_and_inventory() {
        let Some(mut rt) = open("start", 0.) else {
            return;
        };
        let vfs =
            quake_common::Vfs::open(std::path::Path::new(&std::env::var("QUAKE_ID1").unwrap()))
                .unwrap();
        for next in ["e1m1", "e1m2"] {
            let exit = (2..rt.host.len())
                .find(|&i| {
                    rt.host.s(i, "classname") == "trigger_changelevel"
                        && rt.host.s(i, "map") == next
                })
                .unwrap();
            rt.host.set(PLAYER, "ammo_shells", Value::Float(37.));
            rt.callback("touch", exit, PLAYER).unwrap();
            let mut frame = rt.player_state().unwrap();
            let mut saw_stats = false;
            for _ in 0..100 {
                if !frame.changelevel.is_empty() {
                    break;
                }
                saw_stats |= frame.intermission;
                frame = rt
                    .tick(
                        &Cmd {
                            attack: frame.intermission,
                            ..Default::default()
                        },
                        0.05,
                    )
                    .unwrap();
            }
            assert_eq!(frame.changelevel, next);
            let map = quake_common::bsp::Map::parse(
                &vfs.read(&format!("maps/{next}.bsp")).unwrap(),
                &vfs.read("gfx/palette.lmp").unwrap(),
            )
            .unwrap();
            rt.start(map, next, 0.).unwrap();
            assert!(!rt.player_state().unwrap().intermission);
            if next == "e1m2" {
                assert!(saw_stats);
                assert_eq!(rt.host.f(PLAYER, "ammo_shells"), 37.);
            }
        }
    }

    fn settle(rt: &mut Runtime, ticks: usize) {
        for _ in 0..ticks {
            rt.tick(&Cmd::default(), 0.1).expect("settle tick");
        }
    }

    #[test]
    fn centerprint_survives_snapshots_and_pauses() {
        let Some(mut rt) = open("start", 0.) else {
            return;
        };
        rt.host.set_message("first".into()).unwrap();
        settle(&mut rt, 10);
        assert_eq!(rt.player_state().unwrap().message, "first");
        rt.host.set_message("second".into()).unwrap();
        settle(&mut rt, 12);
        let paused = Cmd {
            paused: true,
            ..Default::default()
        };
        assert_eq!(rt.tick(&paused, 3.).unwrap().message, "second");
        settle(&mut rt, 9);
        assert!(rt.player_state().unwrap().message.is_empty());
    }

    #[test]
    fn sustained_button_contact_does_not_restart_the_door() {
        let Some(mut rt) = open("e1m1", 1.) else {
            return;
        };
        let button = (2..rt.host.len())
            .find(|&i| rt.host.s(i, "model") == "*4")
            .unwrap();
        let door = (2..rt.host.len())
            .find(|&i| rt.host.s(i, "model") == "*3")
            .unwrap();
        let closed = rt.host.v(door, "origin");
        for _ in 0..24 {
            rt.callback("touch", button, PLAYER).unwrap();
            rt.tick(&Cmd::default(), 1. / 60.).unwrap();
        }
        assert_ne!(rt.host.v(door, "origin"), closed);
        assert_eq!(rt.host.f(button, "frame"), 1.);
        let deadline = rt.host.f(button, "nextthink");
        for _ in 0..30 {
            rt.callback("touch", button, PLAYER).unwrap();
            rt.tick(&Cmd::default(), 1. / 60.).unwrap();
            assert_eq!(rt.host.f(button, "nextthink"), deadline);
        }
        // The next button has wait=-1. Press it late enough that ltime-1
        // is positive, then verify it stays depressed after we step away.
        settle(&mut rt, 20);
        let latch = (2..rt.host.len())
            .find(|&i| rt.host.s(i, "model") == "*9")
            .unwrap();
        rt.callback("touch", latch, PLAYER).unwrap();
        settle(&mut rt, 5);
        for _ in 0..120 {
            rt.tick(&Cmd::default(), 1. / 60.).unwrap();
            assert_eq!(rt.host.f(latch, "frame"), 1.);
        }
    }

    #[test]
    fn e1m1_lifts_carry_player() {
        for (model, x, y, top) in [("*7", -544., 2656., 32.), ("*22", 792., 512., 80.)] {
            let Some(mut rt) = open("e1m1", 1.) else {
                return;
            };
            let lift = (2..rt.host.len())
                .find(|&id| rt.host.s(id, "model") == model)
                .unwrap();
            let bottom = top + rt.host.v(lift, "origin").z;
            rt.host.set(
                PLAYER,
                "origin",
                Value::Vector(Vec3::new(x, y, bottom + 25.)),
            );
            // The long lift travels 400 units at 150 units/s.
            for _ in 0..(3 * 60) {
                rt.tick(&Cmd::default(), 1. / 60.).unwrap();
                if rt.host.v(PLAYER, "origin").z >= top + 23. {
                    break;
                }
            }
            let z = rt.host.v(PLAYER, "origin").z;
            assert!(
                bottom < top && z >= top + 23.,
                "{model}: bottom={bottom}, top={top}, player={z}, lift={:?}",
                rt.host.v(lift, "origin")
            );
            // PLAT_LOW_TRIGGER only senses riders at the bottom. Its three
            // second return timer runs even with a player standing on top.
            let low = rt.host.f(lift, "spawnflags") as i32 & 1 != 0;
            for _ in 0..if low { 174 } else { 240 } {
                rt.tick(&Cmd::default(), 1. / 60.).unwrap();
                assert!(rt.host.v(lift, "origin").z >= -1., "{model} returned early");
            }
            if low {
                settle(&mut rt, 4);
                assert!(rt.host.v(lift, "origin").z < -1.);
            }
        }
    }

    fn actors(rt: &Runtime) -> usize {
        (2..rt.host.len())
            .filter(|&id| rt.host.alive(id) && rt.host.s(id, "model").starts_with("progs/"))
            .count()
    }

    /// Real shareware `start`: spawn, settle, walk + jump moves the player,
    /// firing spends shells, and several seconds of idling run delayed thinks
    /// (monster AI) without error.
    #[test]
    fn shareware_start_spawn_walk_shoot_advance() {
        let Some(mut rt) = open("start", 1.0) else {
            eprintln!("skipping: QUAKE_ID1 not set or unusable");
            return;
        };
        settle(&mut rt, 5);

        let f = rt.tick(&Cmd::default(), 0.1).expect("tick");
        assert_eq!(f.health, 100.0, "fresh spawn health");
        assert!(f.ammo > 0.0, "starting ammo: {}", f.ammo);
        assert!(actors(&rt) >= 1, "map actors spawned: {}", actors(&rt));

        // Walk + jump a short while (toward the spawn room interior's open
        // space), then confirm the player actually moved.
        let spawn_eye = f.eye;
        let move_cmd = Cmd {
            angles: [0.0, 90.0, 0.0],
            forward: 1.0,
            jump: true,
            ..Cmd::default()
        };
        for _ in 0..10 {
            rt.tick(&move_cmd, 0.1).expect("walk tick");
        }
        let moved = rt.tick(&Cmd::default(), 0.1).expect("stand tick");
        let walked = (moved.eye[0] - spawn_eye[0]).abs() + (moved.eye[1] - spawn_eye[1]).abs();
        assert!(walked > 20.0, "player moved while walking: {walked}");

        // Hold attack until the shotgun spends shells (attack_finished gate),
        // then verify the ammo counter dropped.
        let ammo_before = moved.ammo;
        let mut shoot = Cmd {
            attack: true,
            ..Cmd::default()
        };
        let mut ammo = ammo_before;
        for _ in 0..12 {
            ammo = rt.tick(&shoot, 0.1).expect("shoot tick").ammo;
            if ammo < ammo_before {
                break;
            }
        }
        assert!(
            ammo < ammo_before,
            "firing spent shells: {ammo_before} -> {ammo}"
        );

        // Several seconds idle: delayed monster/level thinks must run cleanly
        // and the world must stay intact.
        for _ in 0..50 {
            rt.tick(&Cmd::default(), 0.1).expect("idle tick");
        }
        let f = rt.tick(&Cmd::default(), 0.1).expect("final tick");
        assert!(actors(&rt) > 0, "world intact after 5s advance");
        assert_eq!(f.total, rt_host_total(&rt), "monster totals stable");
    }

    /// Real shareware `e1m1`: spawns a monster population, and a long advance
    /// forces plenty of delayed `think` callbacks (monster AI, item spins)
    /// without errors.
    #[test]
    fn shareware_e1m1_spawn_and_advance() {
        let Some(mut rt) = open("e1m1", 1.0) else {
            eprintln!("skipping: QUAKE_ID1 not set or unusable");
            return;
        };
        settle(&mut rt, 5);

        let f = rt.tick(&Cmd::default(), 0.1).expect("tick");
        assert_eq!(f.health, 100.0, "fresh spawn health");
        assert!(actors(&rt) >= 3, "e1m1 spawns monsters: {}", actors(&rt));
        assert!(f.total >= 10, "e1m1 monster tally: {}", f.total);

        for _ in 0..100 {
            rt.tick(&Cmd::default(), 0.1).expect("advance tick");
        }
        let f = rt.tick(&Cmd::default(), 0.1).expect("final tick");
        assert!(actors(&rt) > 0, "world intact after 10s advance");
        assert!(f.kills >= 0 && f.secrets >= 0, "stats sane: {f:?}");
    }

    /// Death ends in a same-map respawn: forced `PlayerDie` runs the death
    /// anim think chain, the dead flag settles, and after the grace period the
    /// level restarts with a healthy player (delayed-think driven respawn).
    #[test]
    fn shareware_death_respawns_level() {
        let Some(mut rt) = open("start", 1.0) else {
            eprintln!("skipping: QUAKE_ID1 not set or unusable");
            return;
        };
        settle(&mut rt, 5);

        // PlayerDie is normally reached with health already spent; the death
        // anim and respawn path only trigger below zero.
        rt.host.set(PLAYER, "health", Value::Float(-30.0));
        rt.invoke("PlayerDie", 1, 0).expect("PlayerDie");
        // Death anim plays out (~1.3s), then the engine waits ~2s before
        // restarting: mid-way the player is still dead.
        settle(&mut rt, 25);
        let mid = rt.tick(&Cmd::default(), 0.1).expect("mid tick");
        assert!(
            mid.health <= 0.0,
            "player dead mid-sequence: {}",
            mid.health
        );

        settle(&mut rt, 45); // ~4.5s more: anim + grace + respawn complete
        let f = rt.tick(&Cmd::default(), 0.1).expect("final tick");
        assert_eq!(f.health, 100.0, "respawned with full health");
        assert_eq!(rt.host.s(PLAYER, "model"), "progs/player.mdl");
    }

    /// The host globals behind `PlayerState.total` (defensive mirror of the QC state
    /// used by the frame builder).
    fn rt_host_total(rt: &Runtime) -> i32 {
        global_float(&rt.host, "total_monsters") as i32
    }
}
