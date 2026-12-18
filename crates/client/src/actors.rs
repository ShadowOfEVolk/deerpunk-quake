//! Actors: real Quake alias models (MDL v6) and sprites (SPR) rendered through
//! the native engine SDK (`client_world` entities + `mesh`/`textures`/
//! `materials`), plus transient particle-style effects.
//!
//! Parsing lives in the pure submodules [`mod@palette`], [`mod@mdl`],
//! [`mod@spr`]; this module uploads to the engine and drives one entity per
//! actor. All instances share a static mesh and vertex animation texture.
//! Each actor has one RGBA8 texel selecting two pose rows and their blend.

mod mdl;
mod palette;
mod spr;

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use crate::replicas::Actor as GameActor;
use deerpunk_engine_sdk::engine::components::{
    MeshGroup, MultiMesh3D, TransformComponent, RENDER_LAYER_DEFAULT_DRAW,
};
use deerpunk_engine_sdk::engine::material::MaterialHandle;
use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::engine::resource::mesh_handle::MeshHandle;
use deerpunk_engine_sdk::{Component, EngineApi};
use glam::{Mat3, Quat, Vec3};
use quake_common::game::PlayerState;
use quake_common::Vfs;

const MDL_SHADER: &str = "file://shaders/actor.wgsl";
const SPRITE_SHADER: &str = "file://shaders/actor_sprite.wgsl";

struct MdlModel {
    name: String,
    frames: Vec<mdl::Frame>,
    skins: Vec<mdl::Skin>,
    handle: MeshHandle,
    index_count: u32,
    bounds: ([f32; 3], [f32; 3]),
    // MultiMesh3D retains a pointer, so groups must not move on cache growth.
    groups: RefCell<HashMap<(usize, usize), Box<[MeshGroup; 1]>>>,
}

/// One uploaded SPR model.
struct SprModel {
    /// Pak path it was loaded from, to detect same-slot model replacement.
    name: String,
    core: Rc<spr::Spr>,
    /// One upload per (flat) frame member.
    frames: Vec<SprUpload>,
}

struct SprUpload {
    mat: MaterialHandle,
    width: f32,
    height: f32,
}

/// A live MDL entity: an MDL group attached to a replicated client-world
/// entity, or the first-person viewmodel (which owns its own entity).
struct ModelEnt {
    /// Client-world entity carrying the MultiMesh3D group and the transform.
    world: u64,
    /// QC edict slot: pose-page texel and material `_BaseColor` index.
    slot: usize,
    model: Rc<MdlModel>,
    skin_frame: usize,
    blend: PoseBlend,
    pixel: [u8; 4],
    bound_skin: Option<usize>,
    frame: usize,
    frame_time: f32,
    /// Matched against this frame's entity slice (pruned when unset).
    seen: bool,
}

#[derive(Default)]
struct PoseBlend {
    from: usize,
    to: Option<usize>,
    elapsed: f32,
}

impl PoseBlend {
    fn advance(&mut self, pose: usize, dt: f32, duration: f32) -> [u8; 4] {
        if self.to != Some(pose) {
            self.from = self.to.replace(pose).unwrap_or(pose);
            self.elapsed = 0.0;
        }
        self.elapsed += dt;
        let weight = if self.from == pose {
            1.0
        } else {
            (self.elapsed / duration).min(1.0)
        };
        // Two 10-bit VAT rows and an 8-bit weight, decoded by actor.wgsl.
        [
            self.from as u8,
            pose as u8,
            ((self.from >> 8) | ((pose >> 8) << 2)) as u8,
            (weight * 255.0).round() as u8,
        ]
    }
}

#[test]
fn pose_blend_starts_at_spawn_pose_and_freezes_when_paused() {
    let mut blend = PoseBlend::default();
    assert_eq!(blend.advance(1023, 0.0, 0.1), [255, 255, 15, 255]);
    assert_eq!(blend.advance(257, 0.05, 0.1), [255, 1, 7, 128]);
    assert_eq!(blend.advance(257, 0.0, 0.1), [255, 1, 7, 128]);
    assert_eq!(blend.advance(257, 0.1, 0.1), [255, 1, 7, 255]);
}

const PAGE_SIZE: usize = 256;

struct PosePage {
    uri: String,
    pixels: [u8; PAGE_SIZE * 4],
    dirty: bool,
}

impl PosePage {
    fn upload(&mut self, api: &EngineApi) -> Result<(), String> {
        if self.dirty {
            api.textures
                .update_texture_fmt(&self.uri, PAGE_SIZE as u32, 1, &self.pixels, 1)?;
            self.dirty = false;
        }
        Ok(())
    }
}

/// A live sprite entity: a SPR group attached directly to the replicated
/// client-world entity (transform belongs to the replica layer).
struct SpriteEnt {
    world: u64,
    groups: Box<[MeshGroup; 1]>,
    model: Rc<SprModel>,
    member: usize,
    frame: usize,
    frame_time: f32,
    /// Matched against this frame's entity slice (pruned when unset).
    seen: bool,
}

/// A transient particle-style effect billboard.
struct FxDot {
    world: u64,
    pos: Vec3,
    vel: Vec3,
    born: f32,
    life: f32,
    start: f32,
    end: f32,
    /// Whether the particle is currently live (inactive slots are hidden).
    active: bool,
    /// Owns the single group whose pointer [`multimesh`] handed the engine.
    groups: Box<[MeshGroup; 1]>,
}

struct State {
    palette: Option<Rc<[u8; 1024]>>,
    clock: f32,
    models: HashMap<String, Rc<MdlModel>>,
    sprites: HashMap<String, Rc<SprModel>>,
    /// Shared unit quad for sprites and effects.
    quad: Option<MeshHandle>,
    fx_dot: FxDots,
    mdl_ents: HashMap<u64, ModelEnt>,
    pose_pages: HashMap<usize, PosePage>,
    spr_ents: Vec<SpriteEnt>,
    fx: Vec<FxDot>,
    view_model: Option<ModelEnt>,
    view_model_name: String,
}

pub struct Actors {
    state: State,
}

impl Actors {
    pub fn new() -> Self {
        Self {
            state: State::new(),
        }
    }

    pub fn update(
        &mut self,
        api: &EngineApi,
        state: &PlayerState,
        entities: &[GameActor],
        vfs: &Vfs,
        dt: f32,
    ) -> Result<(), String> {
        self.state.update(api, state, entities, vfs, dt)
    }

    /// Attach the first-person viewmodel to the local camera: every render,
    /// even when no new snapshot arrived. Transform-only (pose/skin come from
    /// the snapshot in [`State::sync_viewmodel`]).
    pub fn view(&mut self, api: &EngineApi, eye: [f32; 3], angles: [f32; 3]) {
        self.state.view(api, eye, angles);
    }

    /// Drive transient particle bursts every render frame (not only on
    /// snapshots) so they move and age with correct lifetime. Call once per
    /// frame after [`Self::update`].
    pub fn tick(&mut self, api: &EngineApi, dt: f32) {
        self.state.tick(api, dt);
    }

    pub fn clear(&mut self, api: &EngineApi) {
        self.state.clear(api);
    }
}

impl Default for Actors {
    fn default() -> Self {
        Self::new()
    }
}

impl State {
    fn new() -> Self {
        Self {
            palette: None,
            clock: 0.0,
            models: HashMap::new(),
            sprites: HashMap::new(),
            quad: None,
            fx_dot: FxDots::default(),
            mdl_ents: HashMap::new(),
            pose_pages: HashMap::new(),
            spr_ents: Vec::new(),
            fx: Vec::new(),
            view_model: None,
            view_model_name: String::new(),
        }
    }

    fn update(
        &mut self,
        api: &EngineApi,
        state: &PlayerState,
        entities: &[GameActor],
        vfs: &Vfs,
        dt: f32,
    ) -> Result<(), String> {
        let dt = dt.min(0.1).max(0.0);
        if self.palette.is_none() {
            self.palette = match palette::load(vfs) {
                Ok(p) => Some(p),
                Err(e) => {
                    // Palette missing → nothing can render; warn once, keep
                    // retrying in case the file appears.
                    log::error!("[quake-client] {e}; models/sprites disabled");
                    return Ok(());
                }
            };
        }
        if self.quad.is_none() {
            let q = api.mesh.create_from_mesh(&Mesh::quad());
            // The shared FX/sprite quad outlives its temporary entity refs
            // (particles/sprites come and go every frame). Pin it so the
            // registry slot is never reclaimed and reused stale.
            if q.is_valid() {
                api.mesh.pin(q);
            }
            self.quad = Some(q);
        }
        self.fx_dot.ensure(api);

        self.sync_models(entities, vfs, dt, api);
        self.sync_viewmodel(state, vfs, dt, api);
        // Edict zero is the world, so its texel is free for the viewmodel.
        for ent in self.mdl_ents.values_mut().chain(self.view_model.iter_mut()) {
            let slot = ent.slot;
            let page_id = slot / PAGE_SIZE;
            let page = self.pose_pages.entry(page_id).or_insert_with(|| PosePage {
                uri: format!("quake://mdl/blend/{page_id}"),
                pixels: [0; PAGE_SIZE * 4],
                dirty: true,
            });
            let start = (slot % PAGE_SIZE) * 4;
            let pixel = &mut page.pixels[start..start + 4];
            if pixel != ent.pixel {
                pixel.copy_from_slice(&ent.pixel);
                page.dirty = true;
            }
        }
        for page in self.pose_pages.values_mut() {
            page.upload(api)?;
        }
        // Material creation resolves the page URI immediately.
        for ent in self.mdl_ents.values_mut().chain(self.view_model.iter_mut()) {
            if ent.bound_skin != Some(ent.skin_frame) {
                bind_model(ent, &self.pose_pages[&(ent.slot / PAGE_SIZE)].uri, api);
            }
        }
        self.sync_sprites(entities, vfs, dt, api);
        self.sync_effects(state, api);
        Ok(())
    }

    /// Advance the effect clock and drive live particles one frame. Call this
    /// every render frame (independent of snapshot arrival) so bursts move and
    /// age smoothly.
    fn tick(&mut self, api: &EngineApi, dt: f32) {
        let dt = dt.min(0.1).max(0.0);
        self.clock += dt;
        self.advance_fx(api, dt);
    }

    /// Move active particles and expire finished ones (hidden at scale 0).
    fn advance_fx(&mut self, api: &EngineApi, dt: f32) {
        let now = self.clock;
        for f in &mut self.fx {
            if !f.active {
                continue;
            }
            let t = (now - f.born) / f.life.max(0.001);
            if t >= 1.0 {
                f.active = false;
                apply_transform(api, f.world, f.pos, Quat::IDENTITY, Vec3::ZERO);
                continue;
            }
            f.pos += f.vel * dt;
            let s = (f.start + (f.end - f.start) * t).max(0.0001);
            apply_transform(api, f.world, f.pos, Quat::IDENTITY, Vec3::splat(s));
        }
    }

    // ── MDL actors ────────────────────────────────────────────────

    /// MDL attachments for replicated actors. The replica layer owns the
    /// client-world entity, its transform and any MultiMesh3D teardown on
    /// model/slot change or disappearance; we cache one attachment per world
    /// entity and drive pose/skin only.
    fn sync_models(&mut self, entities: &[GameActor], vfs: &Vfs, dt: f32, api: &EngineApi) {
        for actor in entities {
            let m = &actor.model;
            let path = m.model_path();
            if m.slot == 1
                || !path
                    .rsplit_once('.')
                    .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("mdl"))
            {
                continue;
            }
            match self.mdl_ents.get_mut(&actor.world) {
                Some(ent) if ent.slot == m.slot as usize && ent.model.name == path => {
                    ent.seen = true;
                    update_model(ent, m.frame as usize, m.skin as usize, dt, self.clock);
                    continue;
                }
                // Model/slot changed: drop the cache entry (the replica layer
                // already removed the stale group); rebind below.
                Some(_) => {
                    self.mdl_ents.remove(&actor.world);
                }
                None => {}
            }
            if let Some(model) = self.load_model(api, vfs, path) {
                let mut ent = model_ent(actor.world, model, m.slot as usize);
                update_model(&mut ent, m.frame as usize, m.skin as usize, dt, self.clock);
                self.mdl_ents.insert(actor.world, ent);
            }
        }
        // Cache entries not matched this frame are stale (world gone or model
        // changed); the replica layer owns any component teardown.
        self.mdl_ents.retain(|_, ent| std::mem::take(&mut ent.seen));
    }

    fn load_model(&mut self, api: &EngineApi, vfs: &Vfs, name: &str) -> Option<Rc<MdlModel>> {
        if let Some(m) = self.models.get(name) {
            return Some(m.clone());
        }
        let pal = self.palette.as_ref()?;
        let bytes = vfs.read(name).ok()?;
        let core = mdl::parse(&bytes, name, &pal[..]).ok()?;
        let model = upload_model(api, core, name)
            .map_err(|err| {
                log::error!("[quake-client] {name}: {err}");
            })
            .ok()?;
        let model = Rc::new(model);
        self.models.insert(name.to_string(), model.clone());
        Some(model)
    }

    fn sync_viewmodel(&mut self, state: &PlayerState, vfs: &Vfs, dt: f32, api: &EngineApi) {
        if state.weapon_model.is_empty() {
            if let Some(ent) = self.view_model.take() {
                destroy(api, ent.world);
            }
            self.view_model_name.clear();
            return;
        }
        if state.weapon_model != self.view_model_name {
            if let Some(ent) = self.view_model.take() {
                destroy(api, ent.world);
            }
            self.view_model_name = state.weapon_model.clone();
            if let Some(model) = self.load_model(api, vfs, &state.weapon_model) {
                let world = api.client_world.spawn();
                api.client_world.set(
                    world,
                    TransformComponent::index(),
                    TransformComponent::default(),
                );
                self.view_model = Some(model_ent(world, model, 0));
            }
        }
        // Pose/skin come from the snapshot; the transform belongs to the local
        // camera via [`State::view`] (runs every render, not only on snapshot).
        if let Some(ent) = &mut self.view_model {
            update_model(ent, state.weapon_frame, 0, dt, self.clock);
        }
    }

    /// Drive the viewmodel from the local camera (eye + view angles). Called by
    /// the host every render so the weapon stays attached even with no snapshots.
    fn view(&mut self, api: &EngineApi, eye: [f32; 3], angles: [f32; 3]) {
        if let Some(ent) = &self.view_model {
            apply_transform(
                api,
                ent.world,
                Vec3::from(eye),
                quat_from_angles(angles),
                Vec3::ONE,
            );
        }
    }

    /// SPR replicas: attach one sprite group directly to the replicated
    /// entity. The replica layer owns the transform and any MultiMesh3D
    /// teardown; we cache one attachment per world entity and drive frames.
    fn sync_sprites(&mut self, entities: &[GameActor], vfs: &Vfs, dt: f32, api: &EngineApi) {
        let quad = self.quad; // MeshHandle is Copy
        for actor in entities {
            let path = actor.model.model_path();
            if !path
                .rsplit_once('.')
                .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("spr"))
            {
                continue;
            }
            let Some(quad) = quad else { return };
            match self.spr_ents.iter().position(|e| e.world == actor.world) {
                Some(i) if self.spr_ents[i].model.name == path => {
                    let ent = &mut self.spr_ents[i];
                    ent.seen = true;
                    update_sprite_ent(ent, actor.model.frame as usize, dt, quad, api);
                }
                // Vanished or switched models: drop the cache entry (the
                // replica layer already removed the stale group); rebind.
                i => {
                    if let Some(i) = i {
                        self.spr_ents.swap_remove(i);
                    }
                    if let Some(model) = self.load_sprite(api, vfs, path) {
                        let mut ent = attach_sprite(api, model, actor.world, quad);
                        update_sprite_ent(&mut ent, actor.model.frame as usize, dt, quad, api);
                        self.spr_ents.push(ent);
                    }
                }
            }
        }
        // Unmatched entries are stale; the replica layer owns teardown.
        self.spr_ents.retain_mut(|e| std::mem::take(&mut e.seen));
    }

    fn load_sprite(&mut self, api: &EngineApi, vfs: &Vfs, name: &str) -> Option<Rc<SprModel>> {
        if let Some(m) = self.sprites.get(name) {
            return Some(m.clone());
        }
        let pal = self.palette.as_ref()?;
        let bytes = vfs.read(name).ok()?;
        let core = spr::parse(&bytes, name, &pal[..]).ok()?;
        let model = Rc::new(upload_sprite(api, core, name));
        self.sprites.insert(name.to_string(), model.clone());
        Some(model)
    }

    fn sync_effects(&mut self, state: &PlayerState, api: &EngineApi) {
        let now = self.clock;
        self.fx.retain_mut(|f| {
            if f.active {
                true
            } else {
                destroy(api, f.world);
                false
            }
        });
        let quad = self.quad;
        for e in &state.effects {
            let Some(quad) = quad else { continue };
            let (dot, life, end) = classify_effect(e.kind);
            for i in 0..(e.count as usize).clamp(1, 48) {
                let world = api.client_world.spawn();
                api.client_world.set(
                    world,
                    TransformComponent::index(),
                    TransformComponent::default(),
                );
                let group = fx_group(self.fx_dot.mat(dot));
                let groups = Box::new([group]);
                api.client_world.set(
                    world,
                    MultiMesh3D::index(),
                    multimesh(quad, &groups[..], &[u64::MAX]),
                );
                let (pos, vel) = scatter_burst(&e.origin, i);
                apply_transform(api, world, pos, Quat::IDENTITY, Vec3::ONE);
                self.fx.push(FxDot {
                    world,
                    pos,
                    vel,
                    born: now,
                    life,
                    start: 1.0,
                    end,
                    active: true,
                    groups,
                });
            }
        }
    }

    fn clear(&mut self, api: &EngineApi) {
        // Replicated entities are not ours to destroy; detach the MDL group.
        for (world, _) in self.mdl_ents.drain() {
            if api.client_world.is_alive(world) {
                api.client_world.remove(world, MultiMesh3D::index());
            }
        }
        // SPR groups live on replicated entities: detach only, never destroy.
        for e in self.spr_ents.drain(..) {
            if api.client_world.is_alive(e.world) {
                api.client_world.remove(e.world, MultiMesh3D::index());
            }
        }
        if let Some(ent) = self.view_model.take() {
            destroy(api, ent.world);
        }
        for f in self.fx.drain(..) {
            destroy(api, f.world);
        }
        if let Some(q) = self.quad.take() {
            // Drop the pin so the shared quad's slot is reclaimed; a fresh
            // quad is re-created (and re-pinned) on the next update.
            api.mesh.unpin(q);
        }
        self.fx_dot.release(api);
        for m in self.models.values() {
            api.mesh.unpin(m.handle);
            for group in m.groups.borrow().values() {
                api.materials.release(group[0].material.0);
            }
        }
        for m in self.sprites.values() {
            for u in &m.frames {
                if u.mat.0 != 0 {
                    api.materials.release(u.mat.0);
                }
            }
        }
        self.models.clear();
        self.pose_pages.clear();
        self.sprites.clear();
        self.view_model_name.clear();
    }
}

fn destroy(api: &EngineApi, world: u64) {
    if api.client_world.is_alive(world) {
        api.client_world.destroy(world);
    }
}

fn update_model(ent: &mut ModelEnt, frame_index: usize, skin_index: usize, dt: f32, clock: f32) {
    let core = &ent.model;
    let f = frame_index % core.frames.len();
    if ent.frame != f {
        ent.frame = f;
        ent.frame_time = 0.0;
    } else {
        ent.frame_time += dt;
    }
    let mframe = &core.frames[f];
    let pose = if mframe.poses.len() <= 1 {
        mframe.poses[0]
    } else {
        let it = mframe.interval.max(0.001);
        let k = (ent.frame_time / it) as usize % mframe.poses.len();
        mframe.poses[k]
    };
    let nskins = core.skins.len();
    let s = if nskins == 0 { 0 } else { skin_index % nskins };
    let skin_frame = match core.skins.get(s) {
        Some(mdl::Skin::Single(ix)) => *ix,
        Some(mdl::Skin::Group { frames, intervals }) => {
            let it = intervals.first().copied().unwrap_or(0.1).max(0.001);
            let k = (clock / it) as usize % frames.len();
            frames[k]
        }
        None => 0,
    };
    // QuakeC STATE advances at 10 Hz; grouped frames carry their own interval.
    let duration = if mframe.poses.len() > 1 {
        mframe.interval.max(0.001)
    } else {
        0.1
    };
    ent.pixel = ent.blend.advance(pose, dt, duration);
    ent.skin_frame = skin_frame;
}

fn bind_model(ent: &mut ModelEnt, uri: &str, api: &EngineApi) {
    let core = &ent.model;
    let slot = ent.slot;
    let skin_frame = ent.skin_frame;
    let mut groups = core.groups.borrow_mut();
    let group = groups.entry((skin_frame, slot)).or_insert_with(|| {
            let name = &core.name;
            let index = slot % PAGE_SIZE;
            let props = format!(r#"[["_NormalMap","quake://mdl/{name}/skin_{skin_frame}"],["_ORMMap","quake://mdl/{name}/vat"],["_DataMap0","{uri}"],["_BaseColor",[{index},1,1,1]]]"#);
            Box::new([MeshGroup {
                first_index: 0,
                index_count: core.index_count,
                vertex_offset: 0,
                material: MaterialHandle(api.materials.create(MDL_SHADER, "", props.as_bytes())),
                bounds_min: core.bounds.0,
                bounds_max: core.bounds.1,
            }])
        });
    let mm = multimesh(core.handle, &group[..], &[u64::MAX]);
    ent.bound_skin = Some(skin_frame);
    api.client_world.set(ent.world, MultiMesh3D::index(), mm);
}

fn model_ent(world: u64, model: Rc<MdlModel>, slot: usize) -> ModelEnt {
    ModelEnt {
        slot,
        world,
        model,
        skin_frame: usize::MAX,
        blend: PoseBlend::default(),
        pixel: [0; 4],
        bound_skin: None,
        frame: usize::MAX,
        frame_time: 0.0,
        seen: true,
    }
}

fn upload_model(api: &EngineApi, core: mdl::Mdl, name: &str) -> Result<MdlModel, String> {
    let width = core.numverts;
    let height = core.vat.len() / (4 * width);
    api.textures.update_texture_fmt(
        &format!("quake://mdl/{name}/vat"),
        width as u32,
        height as u32,
        &core.vat,
        1,
    )?;
    for (i, rgba) in core.skin_rgba.iter().enumerate() {
        api.textures.update_texture_fmt(
            &format!("quake://mdl/{name}/skin_{i}"),
            core.skinwidth as u32,
            core.skinheight as u32,
            rgba,
            1,
        )?;
    }
    let index_count = (core.vertex_bytes.len() / mdl::VERTEX_STRIDE) as u32;
    let mesh = Mesh {
        vertex_size: mdl::VERTEX_STRIDE as u32,
        vertex_bytes: core.vertex_bytes,
        indices: (0..index_count).collect(),
        bounds_min: core.bounds.0,
        bounds_max: core.bounds.1,
        ..Mesh::empty()
    };
    let handle = api.mesh.create_from_mesh(&mesh);
    if !handle.is_valid() {
        return Err("VAT mesh upload failed".into());
    }
    api.mesh.pin(handle);
    Ok(MdlModel {
        name: core.name,
        frames: core.frames,
        skins: core.skins,
        handle,
        index_count,
        bounds: core.bounds,
        groups: RefCell::new(HashMap::new()),
    })
}

fn upload_sprite(api: &EngineApi, core: spr::Spr, name: &str) -> SprModel {
    let mut frames = Vec::new();
    for (i, f) in core.frames.iter().enumerate() {
        for (j, m) in f.members.iter().enumerate() {
            let uri = format!("quake://spr/{name}/f{i}_{j}");
            let _ = api
                .textures
                .update_texture_fmt(&uri, m.width, m.height, &m.rgba, 1);
            // _BaseColor.xy carries the frame's world dimensions for the
            // billboard shader (the replica owns the transform, scale 1).
            let props = format!(
                "[[\"_NormalMap\",\"{uri}\"],[\"_BaseColor\",[{},{},0,1]]]",
                m.width, m.height
            );
            let mh = MaterialHandle(api.materials.create(SPRITE_SHADER, "", props.as_bytes()));
            frames.push(SprUpload {
                mat: mh,
                width: m.width as f32,
                height: m.height as f32,
            });
        }
    }
    SprModel {
        name: name.to_owned(),
        core: Rc::new(core),
        frames,
    }
}

/// Attach a SPR group to the replicated entity `world` (no transform write;
/// dimensions come from the material `_BaseColor` in the billboard shader).
fn attach_sprite(api: &EngineApi, model: Rc<SprModel>, world: u64, quad: MeshHandle) -> SpriteEnt {
    let src = &model.frames[0];
    let groups = Box::new([sprite_group(src)]);
    api.client_world.set(
        world,
        MultiMesh3D::index(),
        multimesh(quad, &groups[..], &[u64::MAX]),
    );
    SpriteEnt {
        world,
        groups,
        model,
        member: 0,
        frame: usize::MAX,
        frame_time: 0.0,
        seen: true,
    }
}

/// Group for one sprite frame member; bounds follow the frame's pixel size.
fn sprite_group(src: &SprUpload) -> MeshGroup {
    // A billboard can turn in any direction without changing its transform.
    let radius = src.width.hypot(src.height) * 0.5;
    MeshGroup {
        first_index: 0,
        index_count: 6,
        vertex_offset: 0,
        material: src.mat,
        bounds_min: [-radius; 3],
        bounds_max: [radius; 3],
    }
}

fn update_sprite_ent(
    ent: &mut SpriteEnt,
    frame_index: usize,
    dt: f32,
    quad: MeshHandle,
    api: &EngineApi,
) {
    let core = &ent.model.core;
    let nframes = core.frames.len();
    let f = if nframes == 0 {
        0
    } else {
        frame_index % nframes
    };
    if ent.frame != f {
        ent.frame = f;
        ent.frame_time = 0.0;
    } else {
        ent.frame_time += dt;
    }
    let mf = &core.frames[f];
    let member = if mf.members.len() <= 1 {
        0
    } else {
        let it = mf.interval.max(0.001);
        (ent.frame_time / it) as usize % mf.members.len()
    };
    let base: usize = core.frames.iter().take(f).map(|fr| fr.members.len()).sum();
    let flat =
        (base + member.min(mf.members.len() - 1)).min(ent.model.frames.len().saturating_sub(1));
    if flat != ent.member {
        ent.member = flat;
        let new_groups = Box::new([sprite_group(&ent.model.frames[flat])]);
        api.client_world.set(
            ent.world,
            MultiMesh3D::index(),
            multimesh(quad, &new_groups[..], &[u64::MAX]),
        );
        ent.groups = new_groups;
    }
}

/// Group for a glow effect dot (unit quad, one material).
fn fx_group(mat: MaterialHandle) -> MeshGroup {
    MeshGroup {
        first_index: 0,
        index_count: 6,
        vertex_offset: 0,
        material: mat,
        bounds_min: [-0.5, -0.5, 0.0],
        bounds_max: [0.5, 0.5, 0.0],
    }
}

// ── Helpers ─────────────────────────────────────────────────────

fn multimesh(mesh: MeshHandle, groups: &[MeshGroup], mask: &[u64]) -> MultiMesh3D {
    let mut m = [0u64; 4];
    let n = mask.len().min(4);
    m[..n].copy_from_slice(&mask[..n]);
    MultiMesh3D {
        mesh,
        groups: groups.as_ptr(),
        group_count: groups.len() as u32,
        mask: m,
        mask_words: mask.len() as u32,
        layer_mask: RENDER_LAYER_DEFAULT_DRAW,
    }
}

fn apply_transform(api: &EngineApi, world: u64, pos: Vec3, rot: Quat, scale: Vec3) {
    api.client_world.set(
        world,
        TransformComponent::index(),
        TransformComponent {
            position: pos,
            rotation: rot,
            scale,
        },
    );
}

/// Model orientation from Quake angles `[pitch, yaw, roll]` (degrees). Models
/// face +X at yaw 0, so `Rz(yaw)·Ry(pitch)·Rx(roll)`: pitch positive tips the
/// +X axis toward -Z (down), matching the view-angle convention.
fn quat_from_angles(a: [f32; 3]) -> Quat {
    let m = Mat3::from_rotation_z(a[1].to_radians())
        * Mat3::from_rotation_y(a[0].to_radians())
        * Mat3::from_rotation_x(a[2].to_radians());
    Quat::from_mat3(&m)
}

/// Camera basis from view angles (`pitch` positive = looking down).
struct ViewDirs {
    forward: Vec3,
    right: Vec3,
    up: Vec3,
}

fn view_dirs(a: [f32; 3]) -> ViewDirs {
    let (p, y) = (a[0].to_radians(), a[1].to_radians());
    let cp = p.cos();
    let forward = Vec3::new(y.cos() * cp, y.sin() * cp, -p.sin());
    let right = Vec3::new(-y.sin(), y.cos(), 0.0);
    let up = forward.cross(right);
    ViewDirs { forward, right, up }
}

/// Deterministic pseudo-random burst position + velocity around an origin
/// (LCG), so effect particles scatter *and* fly apart instead of piling up.
fn scatter_burst(o: &[f32; 3], i: usize) -> (Vec3, Vec3) {
    let mut x = u64::from(o[0].to_bits()) ^ (i as u64).wrapping_mul(0x9E37_79B9);
    let mut next = || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((x >> 32) as u32 as f32 / u32::MAX as f32) - 0.5
    };
    let off = Vec3::new(next(), next(), next()) * 8.0;
    let dir = off.normalize_or_zero();
    let speed = 40.0 + next().abs() * 80.0;
    (Vec3::from(*o) + off, dir * speed)
}

/// Effect class: `(dot kind, lifetime, end scale)`.
fn classify_effect(kind: u8) -> (usize, f32, f32) {
    match kind {
        0 => (1, 0.45, 3.0), // explosion (orange ball)
        1 => (0, 0.3, 1.2),  // blood (red)
        2 => (2, 0.5, 4.0),  // bright flash (white)
        3 => (3, 0.35, 1.5), // spark (yellow)
        4 => (2, 0.25, 2.0), // pellet impact
        _ => (2, 0.4, 2.0),
    }
}

/// Pre-baked coloured glow dots for transient effects (16×16 radial).
#[derive(Default)]
struct FxDots {
    mats: Vec<MaterialHandle>,
    ready: bool,
}

impl FxDots {
    fn ensure(&mut self, api: &EngineApi) {
        if self.ready {
            return;
        }
        let colors: [[u8; 3]; 4] = [
            [255, 60, 60],   // red
            [255, 170, 40],  // orange
            [255, 250, 230], // white
            [255, 230, 80],  // yellow
        ];
        self.mats = colors
            .iter()
            .map(|c| {
                let rgba = dot_rgba(*c);
                let uri = format!("quake://mdl/_fx/{}_{}_{}", c[0], c[1], c[2]);
                let _ = api.textures.update_texture_fmt(&uri, 16, 16, &rgba, 1);
                let props = format!("[[\"_NormalMap\",\"{uri}\"]]");
                MaterialHandle(api.materials.create(SPRITE_SHADER, "", props.as_bytes()))
            })
            .collect();
        self.ready = true;
    }

    fn mat(&self, i: usize) -> MaterialHandle {
        if self.mats.is_empty() {
            MaterialHandle(0)
        } else {
            self.mats[i % self.mats.len()]
        }
    }

    fn release(&mut self, api: &EngineApi) {
        for &m in &self.mats {
            if m.0 != 0 {
                api.materials.release(m.0);
            }
        }
        self.mats.clear();
        self.ready = false;
    }
}

/// 16×16 soft radial dot in a warm tint.
fn dot_rgba(c: [u8; 3]) -> Vec<u8> {
    const S: usize = 16;
    let mut rgba = vec![0u8; S * S * 4];
    for y in 0..S {
        for x in 0..S {
            let dx = (x as f32 + 0.5 - S as f32 / 2.0) / (S as f32 / 2.0);
            let dy = (y as f32 + 0.5 - S as f32 / 2.0) / (S as f32 / 2.0);
            let a = ((1.0 - (dx * dx + dy * dy).sqrt().max(0.0)) * 255.0) as u8;
            let o = (y * S + x) * 4;
            rgba[o] = c[0];
            rgba[o + 1] = c[1];
            rgba[o + 2] = c[2];
            rgba[o + 3] = a;
        }
    }
    rgba
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_angles_face_plus_x() {
        let q = quat_from_angles([0.0, 0.0, 0.0]);
        let f = q * Vec3::X;
        assert!((f - Vec3::X).length() < 1e-3);
        // Pitch 90° should tip the model's +X toward -Z (looking down).
        let q2 = quat_from_angles([90.0, 0.0, 0.0]);
        let f2 = q2 * Vec3::X;
        assert!(f2.z < -0.99, "pitch down: {f2:?}");
    }

    #[test]
    fn dot_rgba_fades_at_corners() {
        let rgba = dot_rgba([255, 0, 0]);
        assert_eq!(rgba.len(), 16 * 16 * 4);
        assert_eq!(rgba[0], 255); // first pixel red
                                  // Corner pixel (0,0) alpha should be ~0.
        assert!(rgba[3] < 40, "corner alpha {}", rgba[3]);
    }

    #[test]
    fn classify_stays_in_range() {
        for k in 0..=255u8 {
            let (d, life, end) = classify_effect(k);
            assert!(d < 4);
            assert!(life > 0.0 && life <= 1.0);
            assert!(end > 0.0);
        }
    }
}
