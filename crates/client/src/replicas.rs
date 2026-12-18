//! Track the replica itself, never a second entity or a copy of its transform.
use deerpunk_engine_sdk::{engine::components::MultiMesh3D, Component, EngineApi};
use quake_common::replica::QuakeModel;
use std::{cell::RefCell, collections::HashSet};

// OnAdd can fire before replication fills in the prefab's model fields.
thread_local! {
    static PENDING: RefCell<HashSet<u64>> = RefCell::default();
}

extern "C" fn on_model_event(ent: u64) {
    PENDING.with_borrow_mut(|ids| ids.insert(ent));
}

pub(crate) fn register(api: &EngineApi) {
    if !api
        .client_world
        .register_observer("QuakeModel", true, true, on_model_event)
    {
        log::error!("[replicas] failed to register QuakeModel observer");
    }
}

pub(crate) fn clear_pending() {
    PENDING.with_borrow_mut(HashSet::clear);
}

pub struct Actor {
    pub world: u64,
    pub model: QuakeModel,
}

pub(crate) fn collect(api: &EngineApi, actors: &mut Vec<Actor>) {
    let w = &api.client_world;
    let current = |id| w.get::<QuakeModel>(id, QuakeModel::index());
    PENDING.with_borrow_mut(|pending| {
        actors.retain_mut(|actor| {
            let id = actor.world;
            pending.remove(&id);
            if !w.is_alive(id) {
                return false;
            }
            let model = current(id);
            // Detach before another renderer takes over or drops its group storage.
            if model.as_ref().is_none_or(|m| m.model != actor.model.model) {
                w.remove(id, MultiMesh3D::index());
            }
            let Some(model) = model else { return false };
            actor.model = model;
            true
        });
        for world in pending.drain() {
            if w.is_alive(world) {
                if let Some(model) = current(world) {
                    actors.push(Actor { world, model });
                }
            }
        }
    });
}
