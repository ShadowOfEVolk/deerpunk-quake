//! BSP → engine upload + per-frame animation/PVS: one colour atlas (animated
//! frames packed per chain), one baked light atlas (4 style planes per face),
//! tiny per-frame data textures (style LUT + per-texture rects), the
//! worldspawn as ONE `MultiMesh3D` (one group per vis leaf), and each brush
//! submodel as its own `MultiMesh3D` entity (moved and hidden per frame by
//! [`sync_brushes`]). State lives
//! in a thread-local; the caller passes the `EngineApi` (and the parsed
//! map) on every call. All sampling/animation logic lives in
//! `gamedir/shaders/quake_map.wgsl`; per frame only the small lookup textures
//! change — the base atlas never re-uploads.

#[path = "effects.rs"]
mod effects;

use std::cell::RefCell;

use deerpunk_engine_sdk::engine::components::{
    MeshGroup, MultiMesh3D, TransformComponent, RENDER_LAYER_DEFAULT_DRAW,
};
use deerpunk_engine_sdk::engine::material::MaterialHandle;
use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::engine::resource::mesh_handle::MeshHandle;
use deerpunk_engine_sdk::{Component, EngineApi};
use glam::{Quat, Vec3};

use crate::replicas::Actor;
use quake_common::bsp::{Map, Surface};
use quake_common::game::PlayerState;

/// Brush-entity effect flags (quakedef.h) that force fullbright rendering.
const EF_BRIGHTLIGHT: u32 = 4;
const EF_DIMLIGHT: u32 = 8;
/// `_FaceData` row-3 per-face flag bits (byte 12 of each 16-byte row).
const FACE_ALT: u8 = 1; // alternate animation chain (brush entity frame != 0)
const FACE_FULLBRIGHT: u8 = 2; // lit at full intensity (bright/dim light)

/// Colour atlas page width (frames of a chain pack left→right, rows wrap).
const ATLAS_W: u32 = 1024;
/// Hard cap on both atlas page heights (a map exceeding this fails to load).
const MAX_PAGE_H: u32 = 8192;
/// Light atlas page width (4 style planes per face pack left→right).
const LIGHT_W: u32 = 2048;

const ATLAS_URI: &str = "quake://map/atlas";
const LIGHT_URI: &str = "quake://map/light";
const STYLE_URI: &str = "quake://map/styles";
const TEXDATA_URI: &str = "quake://map/texdata";
const FACEDATA_URI: &str = "quake://map/facedata";

/// quake_map.wgsl `#@vertex` stride: pos 12 + normal 12 + uv 8 + light_uv 8
/// + ext_float4_0 float4 (16).
const VERTEX_SIZE: usize = 56;
const SHADER_URI: &str = "file://shaders/quake_map.wgsl";

fn put_u16(bytes: &mut Vec<u8>, v: u32) {
    bytes.extend_from_slice(&(v as u16).to_le_bytes());
}

/// One brush submodel: an independently movable/hideable `MultiMesh3D`
/// entity. Submodel vertices stay in map space, so the entity transform is
/// `T(origin − R·spawn)·R`, with `spawn` the actor origin captured at first
/// sight: identity at rest (Quake movers spawn with their QC origin on the
/// brush, typically its centre), pure translation while moving, and rotation
/// about the brush's own position when only angles change — matching classic
/// `R_RotateForEntity`. Visibility is the group mask bit; an actor missing
/// from the entity list hides the brush.
struct Brush {
    entity: u64,
    /// One group; the pointer identity stays stable across mask-only rewrites.
    group: Vec<MeshGroup>,
    /// Visibility word (bit 0 = visible).
    mask: [u64; 1],
    vis: bool,
    /// `_FaceData` rows of this brush's faces (alt/fullbright flag patches).
    face_first: u32,
    face_count: u32,
    pos: [f32; 3],
    angles: [f32; 3],
    alt: bool,
    fb: bool,
}

/// Everything one loaded map owns; reset wholesale on unload/switch.
struct MapRender {
    entity_world: u64,
    mesh_world: MeshHandle,
    /// Shared mesh holding every brush submodel's faces (map space).
    mesh_bmodel: MeshHandle,
    mat_lit: MaterialHandle,
    /// Caller-owned worldspawn group array the component points at.
    groups: Vec<MeshGroup>,
    /// Group `g`'s vis leaf (`None` = always visible).
    group_leafs: Vec<Option<usize>>,
    /// Caller-owned mask words the component points at (pointer form > 4).
    mask: Vec<u64>,
    /// Leaf of the mask currently written (`usize::MAX` = all-visible).
    cur_leaf: usize,
    /// One movable/hideable brush submodel per BSP submodel (index 1..).
    brushes: Vec<Brush>,
    /// BSP model index → `brushes` slot (for `model="*N"` actors).
    brush_slot: Vec<Option<usize>>,
    /// Per-frame scratch for brush actor matches, reused (no alloc).
    want: Vec<Option<([f32; 3], [f32; 3], bool, bool)>>,
    /// `_FaceData` pixel rows, kept so per-brush flag patches can re-upload
    /// only when they change.
    facedata: Vec<u8>,
    facedata_rows: u32,
    /// Server lightstyle overrides (style index → pattern string), from
    /// `PlayerState.styles`; indices absent from the vec keep stock patterns.
    styles: Vec<(usize, String)>,
    /// Animated textures: (texture, main frames, alt frames).
    anim: Vec<(usize, usize, usize)>,
    /// `_TexData` pixel buffer (rows = textures, 4 texels each); row 3 is
    /// patched and re-uploaded per frame with the current frame indices.
    texdata: Vec<u8>,
    texdata_rows: u32,
}

impl MapRender {
    fn new() -> Self {
        Self {
            entity_world: 0,
            mesh_world: MeshHandle::INVALID,
            mesh_bmodel: MeshHandle::INVALID,
            mat_lit: MaterialHandle(0),
            groups: Vec::new(),
            group_leafs: Vec::new(),
            mask: Vec::new(),
            cur_leaf: usize::MAX,
            brushes: Vec::new(),
            brush_slot: Vec::new(),
            want: Vec::new(),
            facedata: Vec::new(),
            facedata_rows: 0,
            styles: Vec::new(),
            anim: Vec::new(),
            texdata: Vec::new(),
            texdata_rows: 0,
        }
    }
}

thread_local! {
    static STATE: RefCell<MapRender> = RefCell::new(MapRender::new());
}

/// Atlas placement of one texture's first frame: pixel offset + size
/// (parallel to `map.textures`).
#[derive(Clone, Copy)]
struct Placed {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

/// Animation chain of `tex`: (main frames, alternate frames). Chains whose
/// frames disagree in size collapse to the singleton (frames must share the
/// base-rect maths in the shader).
fn anim_chain(map: &Map, tex: usize) -> (Vec<usize>, Vec<usize>) {
    let main = effects::animation_frames(map, tex, false);
    let full = effects::animation_frames(map, tex, true);
    let alt = full[main.len().min(full.len())..].to_vec();
    let (w, h) = (map.textures[tex].width, map.textures[tex].height);
    let ok = main
        .iter()
        .chain(alt.iter())
        .all(|&f| map.textures[f].width == w && map.textures[f].height == h);
    if ok {
        (main, alt)
    } else {
        (vec![tex], Vec::new())
    }
}

/// Shelf-pack the map's textures (each animation chain contiguous) into one
/// RGBA atlas. Returns the pixels, the atlas height and each texture's
/// frame-0 placement.
fn build_atlas(map: &Map) -> Result<(Vec<u8>, u32, Vec<Placed>), String> {
    let mut placed = Vec::with_capacity(map.textures.len());
    let mut rgba: Vec<u8> = Vec::new();
    let mut x = 0u32;
    let mut y = 0u32;
    let mut row_h = 0u32;

    for (i, tex) in map.textures.iter().enumerate() {
        let (w, h) = (tex.width.max(1), tex.height.max(1));
        let (main, alt) = anim_chain(map, i);
        let frames: Vec<usize> = main.into_iter().chain(alt).collect();
        // Chains never straddle a row wrap (frame k must sit at x0 + k*w).
        let run_w = frames.len() as u32 * w;
        if x + run_w > ATLAS_W && x > 0 {
            ensure_rows(&mut rgba, y + row_h);
            y += row_h;
            x = 0;
            row_h = 0;
        }
        if y + h > MAX_PAGE_H {
            return Err(format!(
                "quake-client: colour atlas exceeds {MAX_PAGE_H} rows"
            ));
        }
        placed.push(Placed { x, y, w, h });
        row_h = row_h.max(h);
        ensure_rows(&mut rgba, y + h);
        for f in frames {
            blit_frame(&mut rgba, x, y, w, h, &map.textures[f].rgba);
            x += w;
        }
    }
    let height = (y + row_h).max(1);
    rgba.resize((height * ATLAS_W * 4) as usize, 0);
    Ok((rgba, height, placed))
}

/// Copy one `w×h` RGBA frame to atlas position (x, y).
fn blit_frame(rgba: &mut [u8], x: u32, y: u32, w: u32, h: u32, src: &[u8]) {
    for row in 0..h {
        let d = (((y + row) * ATLAS_W + x) as usize) * 4;
        let s = (row * w) as usize * 4;
        let copy = (w as usize * 4).min(src.len().saturating_sub(s));
        if copy > 0 {
            rgba[d..d + copy].copy_from_slice(&src[s..s + copy]);
        }
    }
}

/// Grow the atlas pixel buffer to hold `rows` rows.
fn ensure_rows(rgba: &mut Vec<u8>, rows: u32) {
    let need = rows as usize * ATLAS_W as usize * 4;
    if rgba.len() < need {
        rgba.resize(need, 0);
    }
}

/// Light-atlas block of one face: placement of the `4*w × h` 4-plane block
/// plus the per-plane sample size. Parallel to `map.surfaces`.
#[derive(Clone, Copy)]
struct LightBlock {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

/// Shelf-pack every face's lightmap (4 style planes side by side, plane s at
/// x + s*w) into the light atlas. Returns pixels, height, and per-surface
/// blocks.
fn build_light_atlas(map: &Map) -> Result<(Vec<u8>, u32, Vec<Option<LightBlock>>), String> {
    let mut blocks: Vec<Option<LightBlock>> = vec![None; map.surfaces.len()];
    let mut rgba: Vec<u8> = Vec::new();
    let mut x = 0u32;
    let mut y = 0u32;
    let mut row_h = 0u32;

    for (si, s) in map.surfaces.iter().enumerate() {
        let Some(l) = &s.light else { continue };
        let (w, h) = (l.width as u32, l.height as u32);
        let bw = 4 * w;
        if x + bw > LIGHT_W {
            ensure_light_rows(&mut rgba, y + row_h);
            y += row_h;
            x = 0;
            row_h = 0;
        }
        if y + h > MAX_PAGE_H {
            return Err(format!(
                "quake-client: light atlas exceeds {MAX_PAGE_H} rows"
            ));
        }
        blocks[si] = Some(LightBlock { x, y, w, h });
        row_h = row_h.max(h);
        ensure_light_rows(&mut rgba, y + h);
        // Planes are contiguous in `samples` in style order; unused planes
        // (past the 255 terminator) stay zero.
        let plane_len = (l.width * l.height) as usize;
        let nstyles = l.styles.iter().position(|&st| st == 255).unwrap_or(4);
        for plane in 0..4u32 {
            if (plane as usize) >= nstyles {
                continue;
            }
            for row in 0..h {
                let d = (((y + row) * LIGHT_W + x + plane * w) as usize) * 4;
                let s0 = plane as usize * plane_len + row as usize * l.width;
                for col in 0..w {
                    let v = l.samples[s0 + col as usize];
                    let p = d + col as usize * 4;
                    rgba[p] = v;
                    rgba[p + 1] = v;
                    rgba[p + 3] = 255;
                }
            }
        }
        x += bw;
    }
    let height = (y + row_h).max(1);
    rgba.resize((height * LIGHT_W * 4) as usize, 0);
    Ok((rgba, height, blocks))
}

/// Grow the light atlas pixel buffer to hold `rows` rows.
fn ensure_light_rows(rgba: &mut Vec<u8>, rows: u32) {
    let need = rows as usize * LIGHT_W as usize * 4;
    if rgba.len() < need {
        rgba.resize(need, 0);
    }
}

/// Append `surf`'s vertices to `bytes` (quake_map.wgsl layout) and its
/// indices to `mesh`, and write its `_FaceData` row (block rect + styles).
/// Returns the face's first index in `mesh`.
fn pack_face(
    bytes: &mut Vec<u8>,
    mesh: &mut Mesh,
    facedata: &mut Vec<u8>,
    surf: &Surface,
    face_id: usize,
    block: Option<&LightBlock>,
) -> u32 {
    let tex_id = surf.texture;
    let base = (bytes.len() / VERTEX_SIZE) as u32;
    let first = mesh.indices.len() as u32;
    for v in &surf.vertices {
        bytes.extend_from_slice(&v.position.map(f32::to_le_bytes).as_flattened());
        bytes.extend_from_slice(&v.normal.map(f32::to_le_bytes).as_flattened());
        bytes.extend_from_slice(&v.uv.map(f32::to_le_bytes).as_flattened());
        bytes.extend_from_slice(&v.light_uv.map(f32::to_le_bytes).as_flattened());
        // `ext_float4_0` @location(4): vec4(tex_id, face_id, 0, 0).
        bytes.extend_from_slice(
            &[tex_id as f32, face_id as f32, 0.0, 0.0]
                .map(f32::to_le_bytes)
                .as_flattened(),
        );
    }
    mesh.indices.extend(surf.indices.iter().map(|&i| base + i));

    let l = surf.light.as_ref();
    let (bx, by, bw, bh) = match block {
        Some(b) => (b.x, b.y, b.w, b.h),
        None => (0, 0, 0, 0),
    };
    put_u16(facedata, bx);
    put_u16(facedata, by);
    put_u16(facedata, bw);
    put_u16(facedata, bh);
    for s in 0..4 {
        facedata.push(l.map(|l| l.styles[s]).unwrap_or(255));
    }
    facedata.extend_from_slice(&[0; 4]);
    first
}

fn surface_bounds(s: &Surface) -> ([f32; 3], [f32; 3]) {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for v in &s.vertices {
        for i in 0..3 {
            min[i] = min[i].min(v.position[i]);
            max[i] = max[i].max(v.position[i]);
        }
    }
    (min, max)
}

pub fn load_map(api: &EngineApi, map: &Map) -> Result<(), String> {
    unload_map(api);
    api.cvar.register("q_alttextures", "0", 0);

    // Textures first — material creation materializes their URIs.
    let (rgba, atlas_h, placed) = build_atlas(map)?;
    api.textures
        .update_texture_fmt(ATLAS_URI, ATLAS_W, atlas_h, &rgba, 0)?;

    let (lrgba, light_h, blocks) = build_light_atlas(map)?;
    api.textures
        .update_texture_fmt(LIGHT_URI, LIGHT_W, light_h.max(1), &lrgba, 1)?;

    // Per-texture `_TexData` rows (rect, frame counts, turb flag).
    let texdata_rows = map.textures.len().max(1) as u32;
    let mut texdata = vec![0u8; texdata_rows as usize * 16];
    let mut anim = Vec::new();
    for (i, tex) in map.textures.iter().enumerate() {
        let pl = &placed[i];
        let row = i * 16;
        texdata[row..row + 2].copy_from_slice(&(pl.x as u16).to_le_bytes());
        texdata[row + 2..row + 4].copy_from_slice(&(pl.y as u16).to_le_bytes());
        texdata[row + 4..row + 6].copy_from_slice(&(pl.w as u16).to_le_bytes());
        texdata[row + 6..row + 8].copy_from_slice(&(pl.h as u16).to_le_bytes());
        let (main, alt) = anim_chain(map, i);
        texdata[row + 8] = main.len().min(255) as u8;
        texdata[row + 9] = alt.len().min(255) as u8;
        let mut flags = 0u8;
        if tex.name.starts_with('*') {
            flags |= 1;
        }
        if tex.name.starts_with("sky") {
            flags |= 2;
        }
        texdata[row + 11] = flags;
        if main.len() > 1 || !alt.is_empty() {
            anim.push((i, main.len(), alt.len()));
        }
    }
    api.textures
        .update_texture_fmt(TEXDATA_URI, 4, texdata_rows, &texdata, 1)?;

    // Style LUT: row 0 = style values (patched per frame), row 1 texel 0 =
    // map time (patched per frame). Byte 255 (unused styles) reads 0.
    // Uploaded before material creation materializes its URI.
    let mut styles_px = vec![0u8; 256 * 2 * 4];
    for p in styles_px.chunks_exact_mut(4) {
        p[3] = 255;
    }
    api.textures
        .update_texture_fmt(STYLE_URI, 256, 2, &styles_px, 1)?;

    // Split faces: worldspawn (PVS leaf groups) vs brush submodels (one
    // entity per BSP model, moved per frame by `sync_brushes`). Triggers,
    // empty faces and bad textures are skipped; sky faces stay in and are
    // sampled on their original polygons by the shader.
    let mut world_faces: Vec<(usize, usize)> = Vec::new(); // (surface, leaf)
    let mut bmodel_surfs: Vec<(usize, Vec<usize>)> = Vec::new(); // (model, surfaces)
    for (si, s) in map.surfaces.iter().enumerate() {
        if s.vertices.is_empty() || s.indices.is_empty() || s.texture >= map.textures.len() {
            continue;
        }
        if map.models.get(s.model).map(|m| m.trigger).unwrap_or(false) {
            continue;
        }
        if s.model == 0 {
            world_faces.push((si, s.leaf));
        }
    }
    for (mi, m) in map.models.iter().enumerate().skip(1) {
        if m.trigger {
            continue;
        }
        let surfs: Vec<usize> = (m.first_face..m.first_face + m.num_faces)
            .filter(|&si| {
                let s = &map.surfaces[si];
                !s.vertices.is_empty() && !s.indices.is_empty() && s.texture < map.textures.len()
            })
            .collect();
        if !surfs.is_empty() {
            bmodel_surfs.push((mi, surfs));
        }
    }
    // Pack faces with sequential face ids (worldspawn sorted by leaf so each
    // leaf group is one contiguous index range).
    world_faces.sort_by_key(|&(_, leaf)| leaf);
    let mut world_mesh = Mesh::empty();
    let mut bmodel_mesh = Mesh::empty();
    let mut bytes: Vec<u8> = Vec::new();
    let mut bbytes: Vec<u8> = Vec::new();
    let mut facedata: Vec<u8> = Vec::new();
    let mut face_id = 0usize;

    struct Packed {
        first: u32,
        count: u32,
        leaf: usize,
        bounds: ([f32; 3], [f32; 3]),
    }
    let mut world_packed: Vec<Packed> = Vec::with_capacity(world_faces.len());
    for &(si, leaf) in &world_faces {
        let first = pack_face(
            &mut bytes,
            &mut world_mesh,
            &mut facedata,
            &map.surfaces[si],
            face_id,
            blocks[si].as_ref(),
        );
        world_packed.push(Packed {
            first,
            count: map.surfaces[si].indices.len() as u32,
            leaf,
            bounds: surface_bounds(&map.surfaces[si]),
        });
        face_id += 1;
    }

    // Per-model pack: each submodel's faces form one contiguous range in the
    // shared bmodel mesh. QC origin is an offset even on the first frame.
    #[derive(Clone, Copy)]
    struct PackedBrush {
        model: usize,
        first: u32,
        count: u32,
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
        face_first: u32,
        face_count: u32,
    }
    let mut packed_brushes: Vec<PackedBrush> = Vec::new();
    for &(mi, ref surfs) in &bmodel_surfs {
        let first = bmodel_mesh.indices.len() as u32;
        let face_first = face_id as u32;
        for &si in surfs {
            pack_face(
                &mut bbytes,
                &mut bmodel_mesh,
                &mut facedata,
                &map.surfaces[si],
                face_id,
                blocks[si].as_ref(),
            );
            face_id += 1;
        }
        let m = &map.models[mi];
        packed_brushes.push(PackedBrush {
            model: mi,
            first,
            count: bmodel_mesh.indices.len() as u32 - first,
            bounds_min: m.mins,
            bounds_max: m.maxs,
            face_first,
            face_count: face_id as u32 - face_first,
        });
    }
    let facedata_rows = face_id.max(1) as u32;
    if face_id == 0 {
        facedata = vec![0u8; 16];
    }
    api.textures
        .update_texture_fmt(FACEDATA_URI, 4, facedata_rows, &facedata, 1)?;

    // Leaf groups: coalesce contiguous same-leaf faces, bounds merged.
    let mut groups: Vec<MeshGroup> = Vec::new();
    let mut group_leafs: Vec<Option<usize>> = Vec::new();
    for pf in &world_packed {
        let leaf = (pf.leaf != usize::MAX).then_some(pf.leaf);
        match (group_leafs.last(), groups.last_mut()) {
            (Some(gl), Some(g)) if *gl == leaf => {
                for i in 0..3 {
                    g.bounds_min[i] = g.bounds_min[i].min(pf.bounds.0[i]);
                    g.bounds_max[i] = g.bounds_max[i].max(pf.bounds.1[i]);
                }
                g.index_count += pf.count;
            }
            _ => {
                groups.push(MeshGroup {
                    first_index: pf.first,
                    index_count: pf.count,
                    vertex_offset: 0,
                    material: MaterialHandle(0), // set below
                    bounds_min: pf.bounds.0,
                    bounds_max: pf.bounds.1,
                });
                group_leafs.push(leaf);
            }
        }
    }

    world_mesh.vertex_bytes = bytes;
    world_mesh.vertex_size = VERTEX_SIZE as u32;
    world_mesh.ensure_local_bounds();
    let world_handle = api.mesh.create_from_mesh(&world_mesh);

    let mut bmodel_handle = MeshHandle::INVALID;
    if !packed_brushes.is_empty() {
        bmodel_mesh.vertex_bytes = bbytes;
        bmodel_mesh.vertex_size = VERTEX_SIZE as u32;
        bmodel_mesh.ensure_local_bounds();
        bmodel_handle = api.mesh.create_from_mesh(&bmodel_mesh);
        if bmodel_handle == MeshHandle::INVALID {
            // Materials are created further down; nothing to release yet.
            return Err("quake-client: brush-submodel mesh upload failed".into());
        }
    }

    // Material (from the one shader file).
    let props = format!(
        "[[\"_BaseMap\",\"{ATLAS_URI}\"],[\"_NormalMap\",\"{LIGHT_URI}\"],\
         [\"_ORMMap\",\"{STYLE_URI}\"],[\"_DataMap0\",\"{TEXDATA_URI}\"],\
         [\"_DataMap1\",\"{FACEDATA_URI}\"]]"
    );
    let mat_lit = MaterialHandle(api.materials.create(SHADER_URI, "", props.as_bytes()));
    if mat_lit.0 == 0 {
        return Err("quake-client: material create failed (shaders/quake_map.wgsl)".into());
    }
    for g in &mut groups {
        g.material = mat_lit;
    }

    if world_handle == MeshHandle::INVALID {
        api.materials.release(mat_lit.0);
        return Err("quake-client: worldspawn mesh upload failed".into());
    }

    // One entity per BSP submodel: a single group into the bmodel mesh,
    // hidden until `sync_brushes` shows its actor.
    let mut brushes: Vec<Brush> = Vec::with_capacity(packed_brushes.len());
    let mut brush_slot: Vec<Option<usize>> = vec![None; map.models.len()];
    for pb in packed_brushes {
        brush_slot[pb.model] = Some(brushes.len());
        brushes.push(Brush {
            entity: 0,
            group: vec![MeshGroup {
                first_index: pb.first,
                index_count: pb.count,
                vertex_offset: 0,
                material: mat_lit,
                bounds_min: pb.bounds_min,
                bounds_max: pb.bounds_max,
            }],
            mask: [0],
            vis: false,
            face_first: pb.face_first,
            face_count: pb.face_count,
            pos: [0.0; 3],
            angles: [0.0; 3],
            alt: false,
            fb: false,
        });
    }

    // Mask storage: bit g = group g visible. Lives here for the whole map —
    // the component points at it (pointer form when > 4 words).
    let words = ((groups.len() + 63) / 64).max(1);
    let mut render = MapRender {
        mesh_world: world_handle,
        mesh_bmodel: bmodel_handle,
        mat_lit,
        groups,
        group_leafs,
        mask: vec![u64::MAX; words],
        brushes,
        brush_slot,
        want: Vec::new(),
        facedata,
        facedata_rows,
        anim,
        texdata,
        texdata_rows,
        ..MapRender::new()
    };

    let w = &api.client_world;
    let e_world = w.spawn();
    w.set(
        e_world,
        TransformComponent::index(),
        TransformComponent::default(),
    );
    w.set(
        e_world,
        MultiMesh3D::index(),
        multimesh(world_handle, &render.groups, &render.mask),
    );
    render.entity_world = e_world;

    if bmodel_handle != MeshHandle::INVALID {
        for b in &mut render.brushes {
            let e = w.spawn();
            w.set(
                e,
                TransformComponent::index(),
                TransformComponent::default(),
            );
            w.set(
                e,
                MultiMesh3D::index(),
                multimesh(bmodel_handle, &b.group, &b.mask),
            );
            b.entity = e;
        }
    }

    let (ngroups, nworld, nsub, nbrush) = (
        render.groups.len(),
        world_faces.len(),
        bmodel_surfs.iter().map(|(_, s)| s.len()).sum::<usize>(),
        render.brushes.len(),
    );
    let nanim = render.anim.len();
    STATE.replace(render);
    log::info!(
        "[quake-client] map loaded: {nworld} world faces in {ngroups} leaf groups, \
         {nsub} submodel faces as {nbrush} brushes (atlas {ATLAS_W}x{atlas_h}, \
         light {LIGHT_W}x{light_h}, {} textures, {nanim} animated)",
        map.textures.len(),
    );
    Ok(())
}

/// The component value for one write. Identity `(groups, group_count)` is
/// unchanged across sets → the engine treats it as a mask-only rewrite.
fn multimesh(mesh: MeshHandle, groups: &[MeshGroup], mask: &[u64]) -> MultiMesh3D {
    let words = mask.len();
    let mut m = [0u64; 4];
    if words <= 4 {
        m[..words].copy_from_slice(mask);
    } else {
        m[0] = mask.as_ptr() as u64;
    }
    MultiMesh3D {
        mesh,
        groups: groups.as_ptr(),
        group_count: groups.len() as u32,
        mask: m,
        mask_words: words as u32,
        layer_mask: RENDER_LAYER_DEFAULT_DRAW,
    }
}

pub fn unload_map(api: &EngineApi) {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        let w = &api.client_world;
        for e in [st.entity_world]
            .into_iter()
            .chain(st.brushes.iter().map(|b| b.entity))
        {
            if e != 0 && w.is_alive(e) {
                w.destroy(e);
            }
        }
        if st.mat_lit.0 != 0 {
            api.materials.release(st.mat_lit.0);
        }
        *st = MapRender::new();
    });
}

/// Per-frame: style LUT + map time, texture animation frame indices, and PVS.
/// A leaf change is one component write; the lookup
/// textures are a few KB per frame and the base atlas never re-uploads.
pub fn update_frame(api: &EngineApi, map: &Map, eye: [f32; 3], seconds: f32) {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if st.entity_world == 0 || st.groups.is_empty() {
            return;
        }
        // One plain `&mut MapRender` so disjoint field borrows type-check.
        let st = &mut *st;

        // Style values (row 0, stored v/2) + map time (row 1 texel 0,
        // little-endian u32 of seconds*64): one 2 KB upload.
        let mut styles_px = vec![0u8; 256 * 2 * 4];
        for (i, p) in styles_px.chunks_exact_mut(4).enumerate() {
            if i < 256 {
                let ovr = st
                    .styles
                    .iter()
                    .find(|(s, _)| *s == i)
                    .map(|(_, pat)| pat.as_str());
                let v = effects::style_value_ovr(i as u8, seconds, ovr);
                p[0] = (v * 0.5 * 255.0).round().clamp(0.0, 255.0) as u8;
                p[3] = 255;
            } else if i == 256 {
                let t = (seconds.max(0.0) * 64.0) as u32;
                p.copy_from_slice(&t.to_le_bytes());
            }
        }
        let _ = api
            .textures
            .update_texture_fmt(STYLE_URI, 256, 2, &styles_px, 1);

        // Texture animation at 5 fps: patch row 3, re-upload `_TexData`.
        if !st.anim.is_empty() {
            let frame = |n: usize| {
                if n == 0 {
                    0u8
                } else {
                    ((seconds.max(0.0) * 5.0) as usize % n) as u8
                }
            };
            for a in 0..st.anim.len() {
                let (tex, n_main, n_alt) = st.anim[a];
                let row = tex * 16 + 12;
                st.texdata[row] = frame(n_main);
                st.texdata[row + 1] = frame(n_alt);
            }
            let _ =
                api.textures
                    .update_texture_fmt(TEXDATA_URI, 4, st.texdata_rows, &st.texdata, 1);
        }

        // PVS: outside the tree / solid void / degenerate VIS → show
        // everything rather than nothing. `r_nopvs 1` pins every group.
        let nopvs = api.cvar.get_f32_or("r_nopvs", 0.0) != 0.0;
        let leaf = if nopvs {
            usize::MAX
        } else {
            map.leaf_at(eye).unwrap_or(usize::MAX)
        };
        if leaf == st.cur_leaf {
            return;
        }
        let all = nopvs || leaf == usize::MAX || leaf == 0 || leaf >= map.leafs.len();
        for (g, gl) in st.group_leafs.iter().enumerate() {
            let bit = 1u64 << (g % 64);
            let word = &mut st.mask[g / 64];
            if all || gl.is_none() || *gl == Some(0) || map.leaf_visible(leaf, gl.unwrap()) {
                *word |= bit;
            } else {
                *word &= !bit;
            }
        }
        api.client_world.set(
            st.entity_world,
            MultiMesh3D::index(),
            multimesh(st.mesh_world, &st.groups, &st.mask),
        );
        st.cur_leaf = leaf;
    });
}

/// Per-frame brush submodel sync from the server snapshot. Each `Actor` with
/// `model="*N"` positions submodel N at `origin`/`angles`; an actor absent
/// from the entity list hides the brush (removed). A nonzero `frame` toggles
/// the brush's animated textures to their alternate chain; `effects`
/// EF_BRIGHTLIGHT/EF_DIMLIGHT forces fullbright rendering. Only changed
/// state triggers component writes (mask-only for visibility, transform for
/// movement) plus one `_FaceData` re-upload when a flag flips.
pub fn sync_brushes(api: &EngineApi, state: &PlayerState, entities: &[Actor]) {
    STATE.with(|s| {
        let mut st = s.borrow_mut();
        if st.entity_world == 0 {
            return;
        }
        let st = &mut *st;
        // Server lightstyle overrides (dynamic QC styles); absent indices
        // fall back to the client-side stock patterns.
        if st.styles != state.styles {
            st.styles = state.styles.clone();
        }
        if st.brushes.is_empty() {
            return;
        }
        st.want.clear();
        st.want.resize(st.brushes.len(), None);
        for a in entities {
            let Some(rest) = a.model.model_path().strip_prefix('*') else {
                continue;
            };
            let Ok(n) = rest.parse::<usize>() else {
                continue;
            };
            let Some(&Some(slot)) = st.brush_slot.get(n) else {
                continue;
            };
            st.want[slot] = Some((
                a.origin,
                a.angles,
                a.frame != 0,
                (a.effects & (EF_BRIGHTLIGHT | EF_DIMLIGHT)) != 0,
            ));
        }
        let w = &api.client_world;
        let mut facedata_dirty = false;
        for (slot, want) in st.want.iter().enumerate() {
            let b = &mut st.brushes[slot];
            let Some((pos, angles, alt, fb)) = *want else {
                if b.vis {
                    b.vis = false;
                    b.mask[0] = 0;
                    w.set(
                        b.entity,
                        MultiMesh3D::index(),
                        multimesh(st.mesh_bmodel, &b.group, &b.mask),
                    );
                }
                continue;
            };
            if !b.vis || b.pos != pos || b.angles != angles {
                b.pos = pos;
                b.angles = angles;
                let rot = brush_rotation(angles);
                w.set(
                    b.entity,
                    TransformComponent::index(),
                    TransformComponent {
                        position: Vec3::from(pos),
                        rotation: rot,
                        scale: Vec3::ONE,
                    },
                );
            }
            if !b.vis {
                b.vis = true;
                b.mask[0] = 1;
                w.set(
                    b.entity,
                    MultiMesh3D::index(),
                    multimesh(st.mesh_bmodel, &b.group, &b.mask),
                );
            }
            if b.alt != alt || b.fb != fb {
                b.alt = alt;
                b.fb = fb;
                let flag = if alt { FACE_ALT } else { 0 } | if fb { FACE_FULLBRIGHT } else { 0 };
                for f in 0..b.face_count {
                    st.facedata[(b.face_first + f) as usize * 16 + 12] = flag;
                }
                facedata_dirty = true;
            }
        }
        if facedata_dirty {
            let _ =
                api.textures
                    .update_texture_fmt(FACEDATA_URI, 4, st.facedata_rows, &st.facedata, 1);
        }
    });
}

/// Quake angles → rotation: yaw counter-clockwise around +Z, pitch positive
/// down (negated around Y), roll around X — mirroring the classic
/// `R_RotateForEntity` order (glRotatef yaw → -pitch → roll).
fn brush_rotation(angles: [f32; 3]) -> Quat {
    Quat::from_rotation_z(angles[1].to_radians())
        * Quat::from_rotation_y(-angles[0].to_radians())
        * Quat::from_rotation_x(angles[2].to_radians())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn zero_angles_are_identity() {
        assert_eq!(brush_rotation([0.0; 3]), Quat::IDENTITY);
    }

    #[test]
    fn quake_yaw_is_ccw_from_x() {
        let f = brush_rotation([0.0, 90.0, 0.0]) * Vec3::X;
        assert!(
            (f - Vec3::Y).length() < 1e-5,
            "yaw 90 should turn +X to +Y, got {f:?}"
        );
    }

    #[test]
    fn quake_pitch_positive_down_negates_y_axis() {
        let f = brush_rotation([90.0, 0.0, 0.0]) * Vec3::X;
        assert!(
            (f - Vec3::Z).length() < 1e-5,
            "pitch 90 should map +X to +Z, got {f:?}"
        );
    }
}
