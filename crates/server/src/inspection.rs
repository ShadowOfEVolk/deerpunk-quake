//! Inspector-visible mirror of the QC entity state as ECS components.
//!
//! QuakeEdict identifies the entity holding the server-only QuakeFields words.
//! Only visible entities need a network prefab.

use deerpunk_engine_sdk::{game_component, Component, EngineApi};
use glam::{EulerRot, Quat, Vec3};
use quake_common::replica;

/// Fixed classname buffer size (any Quake classname fits; longer truncates).
pub const EDICT_CLASSNAME_MAX: usize = 32;

/// QC edict identity: BSP slot + spawn classname (inspector-visible mirror).
#[game_component(layout)]
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuakeEdict {
    pub generation: u64,
    pub slot: u32,
    /// Spawn classname, NUL-padded UTF-8 (read up to the first NUL).
    pub classname: [u8; EDICT_CLASSNAME_MAX],
}

impl QuakeEdict {
    pub(crate) fn new(slot: usize, generation: u64, classname: &str) -> Self {
        let mut this = Self {
            generation,
            slot: slot as u32,
            classname: [0; EDICT_CLASSNAME_MAX],
        };
        let bytes = classname.as_bytes();
        let n = bytes.len().min(EDICT_CLASSNAME_MAX - 1);
        this.classname[..n].copy_from_slice(&bytes[..n]);
        this
    }

    /// Classname up to the first NUL.
    pub fn classname(&self) -> &str {
        let len = self
            .classname
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.classname.len());
        std::str::from_utf8(&self.classname[..len]).unwrap_or_default()
    }
}

/// QC `velocity` vector (inspector-visible mirror, no replication).
#[game_component(layout)]
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct QuakeVelocity {
    pub velocity: Vec3,
}

/// Prefab spawned for renderable edicts; its `NetworkEntity` drives replication.
pub(crate) const ACTOR_PREFAB: &str = "quake_actor";

/// Live QC state mirrored onto the entity each tick (also the change key).
#[derive(Clone, PartialEq)]
pub(crate) struct MirrorState {
    pub origin: Vec3,
    pub angles: Vec3,
    pub velocity: Vec3,
    pub health: f32,
    pub model: Option<replica::QuakeModel>,
}

/// Register all inspector components (idempotent: slots cache the ids).
pub(crate) fn register(api: &EngineApi) {
    replica::register(api);
    for id in [
        QuakeEdict::register(api),
        QuakeVelocity::register(api),
        deerpunk_engine_common::components::TransformComponent::register(api),
    ] {
        if id == 0 {
            log::warn!("[inspection] component registration dropped by host");
        }
    }
}

pub(crate) fn identify(api: &EngineApi, entity: u64, link: QuakeEdict) {
    api.world.set(entity, QuakeEdict::index(), link);
    api.world
        .set_entity_name(entity, &format!("{} #{}", link.classname(), link.slot));
}

/// Quake angles (degrees, pitch/yaw/roll) → engine rotation.
fn angles_to_quat(angles: Vec3, brush: bool) -> Quat {
    // BSP submodels use the opposite pitch convention to alias models.
    let pitch = if brush { -angles.x } else { angles.x };
    Quat::from_euler(
        EulerRot::ZYX,
        angles.y.to_radians(),
        pitch.to_radians(),
        angles.z.to_radians(),
    )
}

pub(crate) fn update(api: &EngineApi, id: u64, state: &MirrorState) {
    let tf = deerpunk_engine_common::components::TransformComponent {
        position: state.origin,
        rotation: angles_to_quat(
            state.angles,
            state
                .model
                .as_ref()
                .is_some_and(|m| m.model_path().starts_with('*')),
        ),
        scale: Vec3::ONE,
    };
    api.world.set(
        id,
        deerpunk_engine_common::components::TransformComponent::index(),
        tf,
    );
    api.world.set(
        id,
        QuakeVelocity::index(),
        QuakeVelocity {
            velocity: state.velocity,
        },
    );
    if let Some(model) = state.model {
        api.world.set(id, replica::QuakeModel::index(), model);
    }
    api.world.set(
        id,
        replica::QuakeHealth::index(),
        replica::QuakeHealth {
            health: state.health,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replicated_brush_rotation_preserves_quake_axes() {
        assert_eq!(angles_to_quat(Vec3::ZERO, true), Quat::IDENTITY);
        let yaw = Vec3::Y * 90.;
        let pitch = Vec3::X * 90.;
        assert!((angles_to_quat(yaw, true) * Vec3::X - Vec3::Y).length() < 1e-5);
        assert!((angles_to_quat(pitch, true) * Vec3::X - Vec3::Z).length() < 1e-5);
        assert!((angles_to_quat(pitch, false) * Vec3::X + Vec3::Z).length() < 1e-5);
    }

    #[test]
    fn edict_classname_truncates_and_reads_back() {
        let e = QuakeEdict::new(7, 12, "monster_army");
        assert_eq!(e.slot, 7);
        assert_eq!(e.classname(), "monster_army");

        let long = "x".repeat(EDICT_CLASSNAME_MAX + 4);
        let e = QuakeEdict::new(0, 13, &long);
        assert_eq!(e.classname(), &"x".repeat(EDICT_CLASSNAME_MAX - 1));
    }
}
