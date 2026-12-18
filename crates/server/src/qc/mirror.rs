//! Publish render and inspector fields on the entity that owns the VM words.
use super::Runtime;
use crate::inspection::{self, MirrorState, QuakeEdict};
use deerpunk_engine_sdk::EngineApi;
use glam::Vec3;
use quake_common::replica::QuakeModel;

pub(super) struct Mirror {
    link: QuakeEdict,
    state: MirrorState,
    /// World-space AABB bounds whose PVS zones were last pushed to the engine
    /// for this edict's Flecs entity; `None` when never pushed / invisible.
    zones: Option<(Vec3, Vec3)>,
}

impl Runtime {
    pub(crate) fn sync_mirrors(&mut self, api: &EngineApi) -> anyhow::Result<()> {
        let host = &mut self.host;
        self.mirrors.resize_with(host.len(), || None);
        for (slot, entry) in self.mirrors.iter_mut().enumerate() {
            let Some(generation) = host.incarnation(slot) else {
                *entry = None;
                continue;
            };
            if entry
                .as_ref()
                .is_some_and(|m| host.resolve_edict(m.link.slot, m.link.generation) != Some(slot))
            {
                *entry = None;
            }
            let link = QuakeEdict::new(slot, generation, host.classname(slot));
            let path = host.string_field(slot, "model");
            let visible = slot != 0 && !path.is_empty();
            let bounds = visible.then(|| (host.v(slot, "absmin"), host.v(slot, "absmax")));
            let state = MirrorState {
                origin: host.v(slot, "origin"),
                angles: host.v(slot, "angles"),
                velocity: host.v(slot, "velocity"),
                health: host.f(slot, "health"),
                model: visible.then(|| {
                    QuakeModel::new(
                        slot,
                        path,
                        host.f(slot, "frame"),
                        host.f(slot, "skin"),
                        host.f(slot, "effects"),
                    )
                }),
            };
            if entry
                .as_ref()
                .is_some_and(|m| m.link == link && m.state == state && m.zones == bounds)
            {
                continue;
            }
            // A new edict starts as a plain entity. Never cache a Flecs pointer
            // across a prefab change or a component add (both can move rows).
            let changed = entry.as_ref().is_some_and(|m| m.state.model.is_some()) != visible;
            if changed {
                let id = if visible {
                    api.world
                        .spawn_prefab(inspection::ACTOR_PREFAB)
                        .map_err(anyhow::Error::msg)?
                } else {
                    api.world.spawn()
                };
                host.edicts.rebind(slot, id);
            }
            let id = host
                .edicts
                .entity(slot)
                .ok_or_else(|| anyhow::anyhow!("missing Flecs edict {slot}"))?;
            if changed || entry.as_ref().is_none_or(|m| m.link != link) {
                inspection::identify(api, id, link);
            }
            inspection::update(api, id, &state);
            if bounds != entry.as_ref().and_then(|m| m.zones) {
                if let (Some(map), Some((mn, mx))) = (host.map.as_ref(), bounds) {
                    // Zero-based zone ids for all non-solid leaves touching the
                    // world AABB; empty membership clears the restriction.
                    // Degenerate bounds (point entities) stay unfiltered.
                    if mn.x < mx.x && mn.y < mx.y && mn.z < mx.z {
                        map.leafs_touching_box(
                            mn.to_array(),
                            mx.to_array(),
                            &mut self.leaf_stack,
                            &mut self.touched_zones,
                        )
                        .map_err(anyhow::Error::msg)?;
                    } else {
                        self.touched_zones.clear();
                    }
                    api.visibility.set_zones(id, &self.touched_zones)?;
                }
            }
            *entry = Some(Mirror {
                link,
                state,
                zones: bounds,
            });
        }
        Ok(())
    }
}
