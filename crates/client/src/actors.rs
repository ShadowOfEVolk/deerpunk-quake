//! Actors: real Quake alias models (MDL v6) and sprites (SPR) rendered through
//! the native engine SDK (`client_world` entities + `mesh`/`textures`/
//! `materials`), plus transient particle-style effects.
//!
//! Parsing lives in the pure submodules [`mod@palette`], [`mod@mdl`],
//! [`mod@spr`]; this module uploads to the engine and drives one entity per
//! actor. Animation is CPU-side pose/skin picking: every pose's interleaved
//! vertex bytes are built once and cached per model, and per frame a pose
//! change is a single `update_from_mesh` — the steady state is just one
//! `TransformComponent` write per entity. A missing/unloadable model is
//! skipped (its actor silently dropped), never an error.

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

/// Alias-model vertex stride: position 12 + normal 12 + uv 8.
const MDL_VERTEX_SIZE: u32 = 32;

/// One uploaded MDL model: every pose's interleaved bytes cached; one material
/// per skin frame.
struct MdlModel {
    /// Pak path it was loaded from, to detect same-slot model replacement.
    name: String,
    core: Rc<mdl::Mdl>,
    /// Material per skin frame (parallel to `core.skin_rgba`).
    skin_mats: Vec<MaterialHandle>,
    indices: Vec<u32>,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    pose_bytes: RefCell<HashMap<usize, Rc<Vec<u8>>>>,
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

/// A live MDL entity (a game actor or the first-person viewmodel).
struct ModelEnt {
    /// Game actor id (`usize::MAX` for the viewmodel).
    id: usize,
    world: u64,
    mesh: Mesh,
    handle: MeshHandle,
    groups: Box<[MeshGroup; 1]>,
    model: Rc<MdlModel>,
    skin_frame: usize,
    pose: usize,
    frame: usize,
    frame_time: f32,
}

/// A live sprite entity.
struct SpriteEnt {
    id: usize,
    world: u64,
    groups: Box<[MeshGroup; 1]>,
    model: Rc<SprModel>,
    member: usize,
    frame: usize,
    frame_time: f32,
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
    mdl_ents: Vec<ModelEnt>,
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
            mdl_ents: Vec::new(),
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

    fn sync_models(&mut self, entities: &[GameActor], vfs: &Vfs, dt: f32, api: &EngineApi) {
        let want: HashMap<usize, &GameActor> = entities
            .iter()
            .filter(|a| {
                a.id != 1
                    && a.model
                        .model_path()
                        .rsplit_once('.')
                        .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("mdl"))
            })
            .map(|a| (a.id, a))
            .collect();
        // Drop actors that vanished or switched models on the same slot id.
        self.mdl_ents.retain_mut(|e| match want.get(&e.id) {
            Some(a) if a.model.model_path() == e.model.name => true,
            _ => {
                destroy(api, e.world);
                false
            }
        });
        for actor in want.values() {
            match self.mdl_ents.iter_mut().find(|e| e.id == actor.id) {
                Some(ent) => update_model_actor(ent, actor, dt, self.clock, api),
                None => {
                    if let Some(model) = self.load_model(api, vfs, actor.model.model_path()) {
                        let mut ent = spawn_model(api, model, actor.id);
                        update_model_actor(&mut ent, actor, dt, self.clock, api);
                        self.mdl_ents.push(ent);
                    }
                }
            }
        }
    }

    fn load_model(&mut self, api: &EngineApi, vfs: &Vfs, name: &str) -> Option<Rc<MdlModel>> {
        if let Some(m) = self.models.get(name) {
            return Some(m.clone());
        }
        let pal = self.palette.as_ref()?;
        let bytes = vfs.read(name).ok()?;
        let core = mdl::parse(&bytes, name, &pal[..]).ok()?;
        let model = MdlModel {
            name: name.to_string(),
            ..upload_model(api, core, name)
        };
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
                self.view_model = Some(spawn_model(api, model, usize::MAX));
            }
        }
        // Pose/skin come from the snapshot; the transform belongs to the local
        // camera via [`State::view`] (runs every render, not only on snapshot).
        if let Some(ent) = &mut self.view_model {
            update_model_pose(ent, state.weapon_frame, dt, api);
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

    fn sync_sprites(&mut self, entities: &[GameActor], vfs: &Vfs, dt: f32, api: &EngineApi) {
        let want: HashMap<usize, &GameActor> = entities
            .iter()
            .filter(|a| {
                a.model
                    .model_path()
                    .rsplit_once('.')
                    .is_some_and(|(_, ext)| ext.eq_ignore_ascii_case("spr"))
            })
            .map(|a| (a.id, a))
            .collect();
        // Drop actors that vanished or switched models on the same slot id.
        self.spr_ents.retain_mut(|e| match want.get(&e.id) {
            Some(a) if a.model.model_path() == e.model.name => true,
            _ => {
                destroy(api, e.world);
                false
            }
        });
        let quad = self.quad; // MeshHandle is Copy
        let Some(quad) = quad else { return };
        for actor in want.values() {
            match self.spr_ents.iter_mut().find(|e| e.id == actor.id) {
                Some(ent) => update_sprite_ent(ent, actor, dt, quad, api),
                None => {
                    if let Some(model) = self.load_sprite(api, vfs, actor.model.model_path()) {
                        let mut ent = spawn_sprite(api, model, actor.id, quad);
                        update_sprite_ent(&mut ent, actor, dt, quad, api);
                        self.spr_ents.push(ent);
                    }
                }
            }
        }
    }

    fn load_sprite(&mut self, api: &EngineApi, vfs: &Vfs, name: &str) -> Option<Rc<SprModel>> {
        if let Some(m) = self.sprites.get(name) {
            return Some(m.clone());
        }
        let pal = self.palette.as_ref()?;
        let bytes = vfs.read(name).ok()?;
        let core = spr::parse(&bytes, name, &pal[..]).ok()?;
        let model = SprModel {
            name: name.to_string(),
            ..upload_sprite(api, core, name)
        };
        let model = Rc::new(model);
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
        for e in self.mdl_ents.drain(..) {
            destroy(api, e.world);
        }
        for e in self.spr_ents.drain(..) {
            destroy(api, e.world);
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
            release_mats(api, &m.skin_mats);
        }
        for m in self.sprites.values() {
            for u in &m.frames {
                if u.mat.0 != 0 {
                    api.materials.release(u.mat.0);
                }
            }
        }
        self.models.clear();
        self.sprites.clear();
        self.view_model_name.clear();
    }
}

fn release_mats(api: &EngineApi, mats: &[MaterialHandle]) {
    for &m in mats {
        if m.0 != 0 {
            api.materials.release(m.0);
        }
    }
}

fn destroy(api: &EngineApi, world: u64) {
    if api.client_world.is_alive(world) {
        api.client_world.destroy(world);
    }
}

/// Per-actor update: pose (only rebuilds geometry when the pose changes) +
/// skin + transform.
fn update_model_actor(ent: &mut ModelEnt, actor: &GameActor, dt: f32, clock: f32, api: &EngineApi) {
    update_model_pose(ent, actor.frame, dt, api);
    update_model_skin(ent, actor.skin, clock, api);
    apply_transform(
        api,
        ent.world,
        Vec3::from(actor.origin),
        quat_from_angles(actor.angles),
        Vec3::ONE,
    );
}

/// Select the pose for `frame_index` (stepping pose groups by wall-clock) and
/// re-upload geometry only when the selected pose changes.
fn update_model_pose(ent: &mut ModelEnt, frame_index: usize, dt: f32, api: &EngineApi) {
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
    let mframe = &core.frames[f];
    let pose = if mframe.poses.len() <= 1 {
        mframe.poses[0]
    } else {
        let it = mframe.interval.max(0.001);
        let k = (ent.frame_time / it) as usize % mframe.poses.len();
        mframe.poses[k]
    };
    if ent.pose == pose {
        return;
    }
    ent.pose = pose;
    let bytes = ent.model.pose_bytes_for(pose);
    ent.mesh.vertex_bytes.clear();
    ent.mesh.vertex_bytes.extend_from_slice(&bytes);
    if !api.mesh.update_from_mesh(ent.handle, &ent.mesh) {
        log::warn!("[quake-client] stale mesh for '{}'", core.name);
    }
}

/// Select the active skin frame (stepping group skins by wall-clock) and
/// re-point the entity's single group at its material when it changes.
fn update_model_skin(ent: &mut ModelEnt, skin_index: usize, clock: f32, api: &EngineApi) {
    let core = &ent.model.core;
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
    if skin_frame == ent.skin_frame {
        return;
    }
    ent.skin_frame = skin_frame;
    let group = skin_group_of(ent, skin_frame);
    let new_groups = Box::new([group]);
    let mm = multimesh(ent.handle, &new_groups[..], &[u64::MAX]);
    api.client_world.set(ent.world, MultiMesh3D::index(), mm);
    ent.groups = new_groups;
}

fn skin_group_of(ent: &ModelEnt, skin_frame: usize) -> MeshGroup {
    MeshGroup {
        first_index: 0,
        index_count: ent.model.indices.len() as u32,
        vertex_offset: 0,
        material: ent
            .model
            .skin_mats
            .get(skin_frame)
            .copied()
            .unwrap_or(MaterialHandle(0)),
        bounds_min: ent.model.bounds_min,
        bounds_max: ent.model.bounds_max,
    }
}

/// Create the world entity + first-pose mesh + multimesh for a model.
fn spawn_model(api: &EngineApi, model: Rc<MdlModel>, id: usize) -> ModelEnt {
    let (bmin, bmax) = model.core.bounds;
    let bytes = model.pose_bytes_for(0);
    let mut mesh = Mesh {
        vertex_size: MDL_VERTEX_SIZE,
        vertex_bytes: bytes.as_ref().clone(),
        indices: model.indices.clone(),
        bounds_min: bmin,
        bounds_max: bmax,
        ..Mesh::empty()
    };
    let handle = api.mesh.create_from_mesh(&mesh);
    let world = api.client_world.spawn();
    api.client_world.set(
        world,
        TransformComponent::index(),
        TransformComponent::default(),
    );
    let skin0 = match model.core.skins.first() {
        Some(mdl::Skin::Single(ix)) => *ix,
        Some(mdl::Skin::Group { frames, .. }) => frames[0],
        None => 0,
    };
    let group = MeshGroup {
        first_index: 0,
        index_count: model.indices.len() as u32,
        vertex_offset: 0,
        material: model
            .skin_mats
            .get(skin0)
            .copied()
            .unwrap_or(MaterialHandle(0)),
        bounds_min: bmin,
        bounds_max: bmax,
    };
    let groups = Box::new([group]);
    api.client_world.set(
        world,
        MultiMesh3D::index(),
        multimesh(handle, &groups[..], &[u64::MAX]),
    );
    // Keep the template empty until a pose actually changes.
    mesh.vertex_bytes.clear();
    ModelEnt {
        id,
        world,
        mesh,
        handle,
        groups,
        model,
        skin_frame: skin0,
        pose: 0,
        frame: usize::MAX,
        frame_time: 0.0,
    }
}

impl MdlModel {
    /// Interleaved vertex bytes for `pose`, built once and cached.
    fn pose_bytes_for(&self, pose: usize) -> Rc<Vec<u8>> {
        if let Some(b) = self.pose_bytes.borrow().get(&pose) {
            return b.clone();
        }
        let bytes = Rc::new(mdl::pose_vertex_bytes(&self.core, pose));
        self.pose_bytes.borrow_mut().insert(pose, bytes.clone());
        bytes
    }
}

// ── Uploads ────────────────────────────────────────────────────

fn upload_model(api: &EngineApi, core: mdl::Mdl, name: &str) -> MdlModel {
    // Textures first: material create materializes their URIs.
    let mut skin_mats = Vec::with_capacity(core.skin_rgba.len());
    for (i, rgba) in core.skin_rgba.iter().enumerate() {
        let uri = format!("quake://mdl/{name}/skin_{i}");
        let _ = api.textures.update_texture_fmt(
            &uri,
            core.skinwidth as u32,
            core.skinheight as u32,
            rgba,
            1,
        );
        let props = format!("[[\"_NormalMap\",\"{uri}\"]]");
        let mh = MaterialHandle(api.materials.create(MDL_SHADER, "", props.as_bytes()));
        skin_mats.push(mh);
    }
    let indices: Vec<u32> = (0..core.tris.len() as u32 * 3).collect();
    let (bmin, bmax) = core.bounds;
    MdlModel {
        name: name.to_owned(),
        core: Rc::new(core),
        skin_mats,
        indices,
        bounds_min: bmin,
        bounds_max: bmax,
        pose_bytes: RefCell::new(HashMap::new()),
    }
}

fn upload_sprite(api: &EngineApi, core: spr::Spr, name: &str) -> SprModel {
    let mut frames = Vec::new();
    for (i, f) in core.frames.iter().enumerate() {
        for (j, m) in f.members.iter().enumerate() {
            let uri = format!("quake://spr/{name}/f{i}_{j}");
            let _ = api
                .textures
                .update_texture_fmt(&uri, m.width, m.height, &m.rgba, 1);
            let props = format!("[[\"_NormalMap\",\"{uri}\"]]");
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

fn spawn_sprite(api: &EngineApi, model: Rc<SprModel>, id: usize, quad: MeshHandle) -> SpriteEnt {
    let world = api.client_world.spawn();
    api.client_world.set(
        world,
        TransformComponent::index(),
        TransformComponent::default(),
    );
    let member = 0usize;
    let src = &model.frames[0];
    let group = MeshGroup {
        first_index: 0,
        index_count: 6,
        vertex_offset: 0,
        material: src.mat,
        bounds_min: [-0.5, -0.5, 0.0],
        bounds_max: [0.5, 0.5, 0.0],
    };
    let groups = Box::new([group]);
    api.client_world.set(
        world,
        MultiMesh3D::index(),
        multimesh(quad, &groups[..], &[u64::MAX]),
    );
    SpriteEnt {
        id,
        world,
        groups,
        model,
        member,
        frame: usize::MAX,
        frame_time: 0.0,
    }
}

fn update_sprite_ent(
    ent: &mut SpriteEnt,
    actor: &GameActor,
    dt: f32,
    quad: MeshHandle,
    api: &EngineApi,
) {
    let core = &ent.model.core;
    let nframes = core.frames.len();
    let f = if nframes == 0 {
        0
    } else {
        actor.frame % nframes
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
        let src = &ent.model.frames[flat];
        let group = MeshGroup {
            first_index: 0,
            index_count: 6,
            vertex_offset: 0,
            material: src.mat,
            bounds_min: [-0.5, -0.5, 0.0],
            bounds_max: [0.5, 0.5, 0.0],
        };
        let new_groups = Box::new([group]);
        api.client_world.set(
            ent.world,
            MultiMesh3D::index(),
            multimesh(quad, &new_groups[..], &[u64::MAX]),
        );
        ent.groups = new_groups;
    }
    let src = &ent.model.frames[ent.member];
    let scale = Vec3::new(src.width, src.height, 1.0);
    let rot = upright_quat(actor.angles[1]);
    apply_transform(api, ent.world, Vec3::from(actor.origin), rot, scale);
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

/// Upright camera billboard: quad local X → camera right, Y → world up,
/// Z → camera forward (so the sprite always faces the camera, staying upright).
fn upright_quat(yaw: f32) -> Quat {
    let yaw = yaw.to_radians();
    let fwd = Vec3::new(yaw.cos(), yaw.sin(), 0.0);
    let up = Vec3::Z;
    let right = up.cross(fwd);
    Quat::from_mat3(&Mat3::from_cols(right, up, fwd))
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
    fn upright_quat_stays_upright_and_faces() {
        for &y in &[0.0_f32, 90.0, 45.0, 200.0] {
            let q = upright_quat(y);
            let up = q * Vec3::Y;
            assert!((up - Vec3::Z).length() < 1e-3, "up@yaw={y}");
            // Local +Z points along the camera's forward (yaw on the plane).
            let fwd = q * Vec3::Z;
            let expect = Vec3::new(y.to_radians().cos(), y.to_radians().sin(), 0.0);
            assert!((fwd - expect).length() < 1e-3, "fwd@yaw={y}");
        }
    }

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
