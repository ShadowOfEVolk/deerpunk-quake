//! GPU backend of the HUD overlay: one fullscreen quad sampling a 320x200
//! RGBA page the CPU composites each frame (`hud::draw`). The vertex shader
//! (`shaders/hud.wgsl`) receives positions already in NDC, so the entity
//! transform only carries the eye position to keep the huge-bounds quad
//! from being frustum-culled. The page texture re-uploads only when the
//! composited bytes actually change.

use deerpunk_engine_sdk::engine::components::{
    MeshGroup, MultiMesh3D, TransformComponent, RENDER_LAYER_DEFAULT_DRAW,
};
use deerpunk_engine_sdk::engine::material::MaterialHandle;
use deerpunk_engine_sdk::engine::resource::mesh::Mesh;
use deerpunk_engine_sdk::engine::resource::mesh_handle::MeshHandle;
use deerpunk_engine_sdk::{Component, EngineApi};
use glam::{Quat, Vec3};

/// Virtual page size (Quake's 4:3 HUD space).
pub(super) const PAGE_W: usize = 320;
pub(super) const PAGE_H: usize = 200;

const ATLAS_URI: &str = "quake://hud/atlas";
const SHADER_URI: &str = "file://shaders/hud.wgsl";
/// hud.wgsl `#@vertex` stride: position float3 + uv float2.
const VERTEX_SIZE: usize = 20;

/// One live HUD quad: entity, material and GPU mesh. Drop with
/// [`Canvas::clear`]; all handles are invalid until [`Canvas::new`] succeeds.
pub(super) struct Canvas {
    entity: u64,
    material: u32,
    _groups: Box<[MeshGroup; 1]>,
    /// Last uploaded page; skips duplicate texture uploads.
    last_page: Vec<u8>,
}

/// The NDC fullscreen quad: pos.xy + page uv (v flipped, page origin top-left).
fn quad_mesh() -> Mesh {
    let px = |x: f32, y: f32, u: f32, v: f32| {
        let mut b = [0u8; VERTEX_SIZE];
        b[..12].copy_from_slice(&[x, y, 0.0].map(f32::to_le_bytes).concat());
        b[12..].copy_from_slice(&[u, v].map(f32::to_le_bytes).concat());
        b
    };
    let mut mesh = Mesh::empty();
    mesh.vertex_bytes = [
        px(-1.0, -1.0, 0.0, 1.0),
        px(1.0, -1.0, 1.0, 1.0),
        px(1.0, 1.0, 1.0, 0.0),
        px(-1.0, 1.0, 0.0, 0.0),
    ]
    .concat();
    mesh.vertex_size = VERTEX_SIZE as u32;
    mesh.indices = vec![0, 1, 2, 0, 2, 3];
    // Huge AABB so frustum culling never drops the overlay.
    mesh.bounds_min = [-1.0e6; 3];
    mesh.bounds_max = [1.0e6; 3];
    mesh
}

/// `MultiMesh3D` for the single fullscreen-quad group (mask bit 0 set).
fn hud_group(material: MaterialHandle) -> Box<[MeshGroup; 1]> {
    Box::new([MeshGroup {
        first_index: 0,
        index_count: 6,
        vertex_offset: 0,
        material,
        bounds_min: [-1.0e6; 3],
        bounds_max: [1.0e6; 3],
    }])
}

fn hud_multimesh(mesh: MeshHandle, groups: &[MeshGroup; 1]) -> MultiMesh3D {
    MultiMesh3D {
        mesh,
        groups: groups.as_ptr(),
        group_count: 1,
        mask: [1, 0, 0, 0],
        mask_words: 1,
        layer_mask: RENDER_LAYER_DEFAULT_DRAW,
    }
}

impl Canvas {
    /// Upload the page texture, create the quad mesh + material and spawn the
    /// overlay entity. `page` is a 320x200 RGBA slice (top-left origin).
    pub(super) fn new(api: &EngineApi, page: &[u8]) -> Result<Self, String> {
        debug_assert_eq!(page.len(), PAGE_W * PAGE_H * 4);
        api.textures
            .update_texture_fmt(ATLAS_URI, PAGE_W as u32, PAGE_H as u32, page, 1)?;

        let mesh = api.mesh.create_from_mesh(&quad_mesh());
        if mesh == MeshHandle::INVALID {
            return Err("quake-client: HUD quad mesh upload failed".into());
        }

        let props = format!("[[\"_NormalMap\",\"{ATLAS_URI}\"]]");
        let material = api.materials.create(SHADER_URI, "", props.as_bytes());
        if material == 0 {
            return Err("quake-client: HUD material create failed (shaders/hud.wgsl)".into());
        }

        let entity = api.client_world.spawn();
        let groups = hud_group(MaterialHandle(material));
        api.client_world.set(
            entity,
            TransformComponent::index(),
            TransformComponent::default(),
        );
        api.client_world
            .set(entity, MultiMesh3D::index(), hud_multimesh(mesh, &groups));

        Ok(Canvas {
            entity,
            material,
            _groups: groups,
            last_page: page.to_vec(),
        })
    }

    /// Follow the camera (anti-cull) and refresh the page texture when it
    /// changed. Cheap when the HUD is static: transform write + no upload.
    pub(super) fn update(
        &mut self,
        api: &EngineApi,
        eye: [f32; 3],
        page: &[u8],
    ) -> Result<(), String> {
        debug_assert_eq!(page.len(), PAGE_W * PAGE_H * 4);
        api.client_world.set(
            self.entity,
            TransformComponent::index(),
            TransformComponent {
                position: Vec3::from(eye),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        if page != self.last_page {
            api.textures
                .update_texture_fmt(ATLAS_URI, PAGE_W as u32, PAGE_H as u32, page, 1)?;
            self.last_page.clear();
            self.last_page.extend_from_slice(page);
        }
        Ok(())
    }

    /// Destroy the overlay entity and release the material. Idempotent
    /// (consumes `self`; the engine frees the GPU mesh with the handle drop).
    pub(super) fn clear(self, api: &EngineApi) {
        if self.entity != 0 && api.client_world.is_alive(self.entity) {
            api.client_world.destroy(self.entity);
        }
        if self.material != 0 {
            api.materials.release(self.material);
        }
    }
}
