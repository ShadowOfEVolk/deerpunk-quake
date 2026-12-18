//! Collect renderable replicas from the client's replicated ECS shadow world.
//!
//! The native replication layer spawns one client-world entity per streamed-in
//! QC edict, carrying the shared [`QuakeModel`] game component plus the engine
//! `TransformComponent` (hot fields, interpolated by the engine). Each render
//! frame [`collect`] converts those into wire-free [`Actor`]s for the renderer
//! (models, sprites and brush submodels via `render::sync_brushes`).

use deerpunk_engine_sdk::{engine::components::TransformComponent, Component, EngineApi};
use glam::{EulerRot, Quat};

use quake_common::replica::QuakeModel;

pub struct Actor {
    pub id: usize,
    pub model: QuakeModel,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub frame: usize,
    pub skin: usize,
    pub effects: u32,
}

/// Engine rotation → QC angles (degrees; pitch positive down, matching the
/// server's `Quat::from_euler(ZYX, yaw, pitch, roll)`).
fn quat_to_angles(q: Quat) -> [f32; 3] {
    let (yaw, pitch, roll) = q.to_euler(EulerRot::ZYX);
    [pitch.to_degrees(), yaw.to_degrees(), roll.to_degrees()]
}

/// Snapshot every live replicated actor into `out` (cleared first, so no
/// stale entries survive). `Actor.id` is the QC edict slot from `QuakeModel`,
/// keeping renderer slots stable across frames. Brush models use the `*N`
/// BSP submodel form the brush renderer keys on; unreplicated brushes simply
/// stop appearing and are hidden by `sync_brushes`.
pub(crate) fn collect(api: &EngineApi, ids: &mut Vec<u64>, out: &mut Vec<Actor>) {
    out.clear();
    let w = &api.client_world;
    w.query_into(
        &[QuakeModel::index(), TransformComponent::index()],
        &[],
        ids,
    );
    for &ent in ids.iter() {
        let Some(m) = w.get::<QuakeModel>(ent, QuakeModel::index()) else {
            continue;
        };
        let Some(tf) = w.get::<TransformComponent>(ent, TransformComponent::index()) else {
            continue;
        };
        let model = m.model_path();
        if model.is_empty() {
            continue;
        }
        out.push(Actor {
            id: m.slot as usize,
            model: m,
            origin: tf.position.to_array(),
            angles: quat_to_angles(tf.rotation),
            frame: m.frame as usize,
            skin: m.skin as usize,
            effects: m.effects,
        });
    }
}
