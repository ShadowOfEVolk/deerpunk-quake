//! Classic id1 QuakeC builtins not handled by `host.rs`'s core table.
//!
//! Numbers, arg counts and types come from id1's `defs.qc`
//! (`quake-updated-qc/defs.qc`). `host.rs` dispatches the numbers it
//! implements first; everything else lands here. No signature table: every
//! argument is read through the checked accessors on [`BuiltinArgs`].

use super::args::BuiltinArgs;
use super::host::Host;
use super::types::{EntityRef, QcString, Value};
use super::words::Pool;
use glam::Vec3;
use std::num::NonZeroU64;

use quake_common::game::{Effect, Sound};

const PI: f32 = std::f32::consts::PI;

/// Dispatch for the builtins implemented here. Never called for numbers in
/// `host.rs`'s own table.
pub(super) fn call(host: &mut Host, number: u32, args: BuiltinArgs) -> anyhow::Result<Value> {
    match number {
        1 => {
            let (fwd, right, up) = angle_vectors(args.vector(0)?);
            host.put("v_forward", Value::Vector(fwd));
            host.put("v_right", Value::Vector(right));
            host.put("v_up", Value::Vector(up));
            Ok(Value::Void)
        }
        2 => {
            host.set(
                id_of(args.entity(0)?),
                "origin",
                Value::Vector(args.vector(1)?),
            );
            Ok(Value::Void)
        }
        3 => {
            let name = str_arg(&args, &host.words, 1);
            let ent = id_of(args.entity(0)?);
            host.set(ent, "model", Value::String(args.string(&host.words, 1)?));
            let idx = host.push_model(&name)?;
            host.set(ent, "modelindex", Value::Float(idx as f32));
            if let Some(index) = name.strip_prefix('*').and_then(|n| n.parse::<usize>().ok()) {
                let model = host
                    .map
                    .as_ref()
                    .and_then(|m| m.models.get(index))
                    .ok_or_else(|| anyhow::anyhow!("missing BSP submodel {name}"))?;
                let (mins, maxs) = (Vec3::from(model.mins), Vec3::from(model.maxs));
                host.set(ent, "mins", Value::Vector(mins));
                host.set(ent, "maxs", Value::Vector(maxs));
                host.set(ent, "size", Value::Vector(maxs - mins));
                host.relink(ent, false);
            }
            Ok(Value::Void)
        }
        4 => {
            let ent = id_of(args.entity(0)?);
            let mn = args.vector(1)?;
            let mx = args.vector(2)?;
            host.set(ent, "mins", Value::Vector(mn));
            host.set(ent, "maxs", Value::Vector(mx));
            host.set(ent, "size", Value::Vector(mx - mn));
            let org = host.v(ent, "origin");
            host.set(ent, "absmin", Value::Vector(org + mn));
            host.set(ent, "absmax", Value::Vector(org + mx));
            Ok(Value::Void)
        }
        8 => {
            let ent = id_of(args.entity(0)?);
            let chan = args.float(1)? as i32;
            let name = str_arg(&args, &host.words, 2);
            let volume = args.float(3)?;
            let attenuation = args.float(4)?;
            host.push_sound(Sound {
                name,
                origin: host.v(ent, "origin").to_array(),
                volume,
                attenuation,
                entity: ent,
                channel: chan,
            })?;
            Ok(Value::Void)
        }
        16 => {
            let start = args.vector(0)?;
            let end = args.vector(1)?;
            let nomonsters = args.float(2)? != 0.0;
            let forent = id_of(args.entity(3)?);
            let tr = host.trace(start, end, Vec3::ZERO, Vec3::ZERO, forent, nomonsters);
            host.put("trace_allsolid", Value::Float(bool_f(tr.allsolid)));
            host.put("trace_startsolid", Value::Float(bool_f(tr.startsolid)));
            host.put("trace_fraction", Value::Float(tr.fraction));
            host.put("trace_endpos", Value::Vector(tr.end));
            host.put("trace_plane_normal", Value::Vector(tr.normal));
            host.put("trace_plane_dist", Value::Float(tr.normal.dot(tr.end)));
            host.put("trace_ent", Value::Entity(entity(tr.entity)));
            host.put("trace_inopen", Value::Float(bool_f(tr.inopen)));
            host.put("trace_inwater", Value::Float(bool_f(tr.inwater)));
            Ok(Value::Void)
        }
        17 => Ok(Value::Entity(entity(1))),
        18 => find(host, &args),
        19 => Ok(Value::String(args.string(&host.words, 0)?)),
        20 => {
            let name = str_arg(&args, &host.words, 0);
            host.push_model(&name)?;
            Ok(Value::String(args.string(&host.words, 0)?))
        }
        21 => Ok(Value::Void), // client-only console command
        22 => findradius(host, &args),
        28 => {
            // Debug aid: list every alive entity.
            for id in 1..=host.len() {
                if host.alive(id) {
                    log::debug!(
                        "[qc coredump] ent {} classname \"{}\" origin {}",
                        id,
                        host.s(id, "classname"),
                        host.v(id, "origin")
                    );
                }
            }
            Ok(Value::Void)
        }
        29 | 30 | 46 | 53 | 58 | 59 => Ok(Value::Void),
        32 => {
            let self_id = self_id(host)?;
            let ok = host.walkmove(self_id, args.float(0)?, args.float(1)?);
            Ok(Value::Float(bool_f(ok)))
        }
        34 => {
            let ok = host.droptofloor(self_id(host)?);
            Ok(Value::Float(bool_f(ok)))
        }
        35 => {
            let style = args.float(0)? as usize;
            host.set_style(style, str_arg(&args, &host.words, 1))?;
            Ok(Value::Void)
        }
        40 => {
            let on_floor = host.checkbottom(id_of(args.entity(0)?));
            Ok(Value::Float(bool_f(on_floor)))
        }
        41 => Ok(Value::Float(host.contents(args.vector(0)?) as f32)),
        44 => {
            // shortcut: no auto-aim scan, return unit forward from v_angle
            let ent = id_of(args.entity(0)?);
            let (fwd, _, _) = angle_vectors(host.v(ent, "v_angle"));
            Ok(Value::Vector(if fwd.length() > 0.0 {
                fwd.normalize()
            } else {
                fwd
            }))
        }
        45 => {
            let v = match str_arg(&args, &host.words, 0).as_str() {
                "skill" => host.skill(),
                // singleplayer: deathmatch/coop/teamplay/etc are all off
                _ => 0.0,
            };
            Ok(Value::Float(v))
        }
        48 => {
            let count = args.float(3)? as u8;
            let color = args.float(2)? as u8;
            host.push_effect(Effect {
                origin: args.vector(0)?.to_array(),
                kind: if (67..=74).contains(&color) { 1 } else { 3 },
                count,
                color,
            })?;
            Ok(Value::Void)
        }
        52 => {
            if args.float(0)? == 0.0 {
                host.te.byte(args.float(1)? as u8);
            }
            Ok(Value::Void)
        }
        54 | 55 | 57 => {
            host.te = Default::default();
            Ok(Value::Void)
        }
        56 => {
            if args.float(0)? == 0.0 {
                if let Some(effect) = host.te.coord(args.float(1)?) {
                    host.push_effect(effect)?;
                }
            }
            Ok(Value::Void)
        }
        49 => changeyaw(host),
        51 => Ok(Value::Vector(vectoangles(args.vector(0)?))),
        67 => {
            let self_id = self_id(host)?;
            host.movetogoal(self_id, args.float(0)?);
            Ok(Value::Void)
        }
        68 => Ok(Value::String(args.string(&host.words, 0)?)),
        69 => Ok(Value::Void), // static/brush effect only
        70 => {
            host.change_map(str_arg(&args, &host.words, 0))?;
            Ok(Value::Void)
        }
        72 => Ok(Value::Void),
        73 => {
            host.set_message(str_arg(&args, &host.words, 1))?;
            Ok(Value::Void)
        }
        74 => {
            let pos = args.vector(0)?;
            let name = str_arg(&args, &host.words, 1);
            let volume = args.float(2)?;
            let attenuation = args.float(3)?;
            host.push_sound(Sound {
                name,
                origin: pos.to_array(),
                volume,
                attenuation,
                entity: 0,
                channel: 0,
            })?;
            Ok(Value::Void)
        }
        75 => {
            let name = str_arg(&args, &host.words, 0);
            host.push_model(&name)?;
            Ok(Value::String(args.string(&host.words, 0)?))
        }
        76 | 77 => Ok(Value::String(args.string(&host.words, 0)?)),
        80 => Ok(Value::String(QcString::new(""))),
        82 => Ok(Value::Void),
        n => anyhow::bail!("builtin #{n} not implemented"),
    }
}

/// `find` semantics: return the first alive entity after `start` whose field
/// `fld` equals `match`; `world` (0) when nothing more matches.
fn find(host: &Host, args: &BuiltinArgs) -> anyhow::Result<Value> {
    let start = id_of(args.entity(0)?);
    let field = usize::from(args.field(1)?.offset);
    let needle = args.string_bytes(&host.words, 2)?.unwrap_or_default();
    for id in start.saturating_add(1)..host.len() {
        if !host.alive(id) {
            continue;
        }
        let word = host.edicts.read(id, field);
        if host.words.bytes(word.0) == Some(needle) {
            return Ok(Value::Entity(entity(id)));
        }
    }
    Ok(Value::Entity(None))
}

/// `findradius`: chain together every alive entity within `rad` of `org` via the
/// `.chain` field and return the head (world when none).
fn findradius(host: &mut Host, args: &BuiltinArgs) -> anyhow::Result<Value> {
    let org = args.vector(0)?;
    let rad = args.float(1)?;
    let r2 = rad * rad;
    let mut prev = 0usize;
    let mut head = 0usize;
    for id in 1..=host.len() {
        if !host.alive(id) {
            continue;
        }
        if (host.v(id, "origin") - org).length_squared() <= r2 {
            if prev != 0 {
                host.set(prev, "chain", Value::Entity(entity(id)));
            } else {
                head = id;
            }
            prev = id;
        }
    }
    if prev != 0 {
        host.set(prev, "chain", Value::Entity(None));
    }
    Ok(Value::Entity(entity(head)))
}

/// `ChangeYaw`: turn `self.angles_y` toward `self.ideal_yaw` at
/// `self.yaw_speed * frametime`, taking the shortest way around.
fn changeyaw(host: &mut Host) -> anyhow::Result<Value> {
    let self_id = self_id(host)?;
    let speed = host.f(self_id, "yaw_speed").abs();
    let current = host.v(self_id, "angles").y;
    let ideal = host.f(self_id, "ideal_yaw");
    let mut move_ = ideal - current;
    if move_ > 180.0 {
        move_ -= 360.0;
    }
    if move_ < -180.0 {
        move_ += 360.0;
    }
    move_ = move_.clamp(-speed, speed);
    if move_ == 0.0 {
        return Ok(Value::Void);
    }
    let mut angles = host.v(self_id, "angles");
    angles.y += move_;
    host.set(self_id, "angles", Value::Vector(angles));
    Ok(Value::Void)
}

fn self_id(host: &Host) -> anyhow::Result<usize> {
    match host.global("self") {
        Value::Entity(e) => Ok(id_of(e)),
        _ => Ok(0),
    }
}

/// `makevectors`-style basis for `angles` (pitch=x, yaw=y, roll=z), matching
/// Quake's `AngleVectors`.
fn angle_vectors(a: Vec3) -> (Vec3, Vec3, Vec3) {
    let rad = |d: f32| d * (PI / 180.0);
    let sp = rad(a.x).sin();
    let cp = rad(a.x).cos();
    let sy = rad(a.y).sin();
    let cy = rad(a.y).cos();
    let sr = rad(a.z).sin();
    let cr = rad(a.z).cos();
    let fwd = Vec3::new(cp * cy, cp * sy, -sp);
    let right = Vec3::new(-sr * sp * cy + cr * sy, -sr * sp * sy - cr * cy, -sr * cp);
    let up = Vec3::new(cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp);
    (fwd, right, up)
}

/// Quake's `vectoangles`: returns `[pitch, yaw, roll]` (roll = 0).
fn vectoangles(v: Vec3) -> Vec3 {
    let (pitch, yaw) = if v.x == 0.0 && v.y == 0.0 {
        (if v.z > 0.0 { 90.0 } else { -90.0 }, 0.0)
    } else {
        let mut yaw = v.y.atan2(v.x) * 180.0 / PI;
        if yaw < 0.0 {
            yaw += 360.0;
        }
        let fwd = (v.x * v.x + v.y * v.y).sqrt();
        let mut pitch = v.z.atan2(fwd) * 180.0 / PI;
        if pitch < 0.0 {
            pitch += 360.0;
        }
        (pitch, yaw)
    };
    Vec3::new(pitch, yaw, 0.0)
}

fn id_of(ent: EntityRef) -> usize {
    ent.map(|e| e.get() as usize).unwrap_or(0)
}

fn entity(id: usize) -> EntityRef {
    NonZeroU64::new(id as u64)
}

fn bool_f(b: bool) -> f32 {
    if b {
        1.0
    } else {
        0.0
    }
}

/// Lossy UTF-8 read of a string argument for host APIs that want a `String`.
fn str_arg(args: &BuiltinArgs, pool: &Pool, index: usize) -> String {
    args.string_bytes(pool, index)
        .ok()
        .flatten()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vector/rotation math matches known Quake reference values.
    #[test]
    fn angles_are_quake_standard() {
        // Quake's AngleVectors for yaw 90 (no pitch/roll):
        //   forward = (0, 1, 0), right = (1, 0, 0), up = (0, 0, 1)
        let (fwd, right, up) = angle_vectors(Vec3::new(0.0, 90.0, 0.0));
        assert!((fwd - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-5);
        assert!((right - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);
        assert!((up - Vec3::new(0.0, 0.0, 1.0)).length() < 1e-5);

        // Without pitch/roll, yaw 0 faces +X: forward = (1, 0, 0).
        let (fwd, ..) = angle_vectors(Vec3::new(0.0, 0.0, 0.0));
        assert!((fwd - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);
    }

    #[test]
    fn vectoangles_roundtrip_positive_quadrant() {
        // +X direction -> yaw 0, pitch 0.
        let angles = vectoangles(Vec3::new(1.0, 0.0, 0.0));
        assert!((angles - Vec3::new(0.0, 0.0, 0.0)).length() < 1e-5);
        // +Y -> yaw 90.
        let angles = vectoangles(Vec3::new(0.0, 1.0, 0.0));
        assert!((angles - Vec3::new(0.0, 90.0, 0.0)).length() < 1e-5);
        // Straight up -> pitch +90.
        let angles = vectoangles(Vec3::new(0.0, 0.0, 1.0));
        assert!((angles - Vec3::new(90.0, 0.0, 0.0)).length() < 1e-5);
    }
}
