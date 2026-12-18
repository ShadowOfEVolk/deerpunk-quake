//! Shared replicated components for native prefab replication of QC entities.
//!
//! QuakeC stays authoritative: the server mirror writes these onto the
//! prefab-spawned replica entity each tick, the client reads them (plus the
//! natively interpolated `TransformComponent`) to render. `both` so the
//! component type exists in server and client worlds; `prefab` so the
//! `quake_actor` prefab JSON creates it via the FFI applier (hot/cold field
//! apply only writes into components that already exist).

use deerpunk_engine_sdk::{game_component, EngineApi, PrefabFromValue};
use serde_json::Value;

/// Fixed model-path buffer size (`progs/player.mdl`, `*12`, …; longer truncates).
pub const MODEL_PATH_MAX: usize = 64;

/// Render identity of a replicated QC entity (former `Frame` actor fields).
#[game_component(both, prefab, layout)]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuakeModel {
    /// QC edict slot, also used to address the animation texture.
    #[layout(replicate(cold))]
    pub slot: u32,
    /// QC `model` string, NUL-padded (`*N` for brush submodels).
    #[layout(replicate(hot))]
    pub model: [u8; MODEL_PATH_MAX],
    #[layout(replicate(hot))]
    pub frame: u32,
    #[layout(replicate(hot))]
    pub skin: u32,
    /// QC `effects` bitfield (bright/gib/glow).
    #[layout(replicate(hot))]
    pub effects: u32,
}

impl QuakeModel {
    pub fn new(slot: usize, model: &str, frame: f32, skin: f32, effects: f32) -> Self {
        let mut bytes = [0; MODEL_PATH_MAX];
        let src = model.as_bytes();
        let n = src.len().min(MODEL_PATH_MAX - 1);
        bytes[..n].copy_from_slice(&src[..n]);
        Self {
            slot: slot as u32,
            model: bytes,
            frame: frame as u32,
            skin: skin as u32,
            effects: effects as u32,
        }
    }

    /// Model path up to the first NUL.
    pub fn model_path(&self) -> &str {
        let len = self
            .model
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.model.len());
        std::str::from_utf8(&self.model[..len]).unwrap_or_default()
    }
}

impl PrefabFromValue for QuakeModel {
    fn from_prefab_value(value: &Value) -> Self {
        let field = |k: &str, d: f32| {
            value
                .get(k)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(d)
        };
        Self::new(
            value.get("slot").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            value.get("model").and_then(|v| v.as_str()).unwrap_or(""),
            field("frame", 0.0),
            field("skin", 0.0),
            field("effects", 0.0),
        )
    }
}

/// QC `health` scalar. Lives only on the replicated entity — the inspector
/// mirror deliberately does not duplicate it.
#[game_component(both, prefab, layout)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QuakeHealth {
    #[layout(replicate(hot))]
    pub health: f32,
}

impl PrefabFromValue for QuakeHealth {
    fn from_prefab_value(value: &Value) -> Self {
        Self {
            health: value.get("health").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
        }
    }
}

/// Register the shared replication components (idempotent; server calls this
/// from `inspection::register`, the client at gamelib init).
pub fn register(api: &EngineApi) {
    for id in [QuakeModel::register(api), QuakeHealth::register(api)] {
        if id == 0 {
            log::warn!("[replica] component registration dropped by host");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_path_round_trips_and_truncates() {
        let m = QuakeModel::new(7, "progs/player.mdl", 1.0, 2.0, 3.0);
        assert_eq!(m.slot, 7);
        assert_eq!(m.model_path(), "progs/player.mdl");
        assert_eq!(m.frame, 1);
        assert_eq!(m.skin, 2);
        assert_eq!(m.effects, 3);

        let long = QuakeModel::new(0, &"x".repeat(MODEL_PATH_MAX + 4), 0.0, 0.0, 0.0);
        assert_eq!(long.model_path(), &"x".repeat(MODEL_PATH_MAX - 1));
    }

    #[test]
    fn prefab_defaults() {
        let empty = serde_json::json!({});
        let h = QuakeHealth::from_prefab_value(&empty);
        assert_eq!(h.health, 0.0);
        let m = QuakeModel::from_prefab_value(&empty);
        assert_eq!(m.slot, 0);
        assert_eq!(m.model_path(), "");
        assert_eq!(
            QuakeModel::from_prefab_value(&serde_json::json!({
                "slot": 3, "model": "progs/gib.mdl", "frame": 2, "skin": 1, "effects": 8
            })),
            QuakeModel::new(3, "progs/gib.mdl", 2.0, 1.0, 8.0)
        );
    }
}
