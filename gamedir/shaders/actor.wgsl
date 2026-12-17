// Quake alias model (MDL v6) shader: skinned-by-pose meshes with a simple
// directional light. The mesh is a single skin-sampled interleaved stream
// (position float3, normal float3, uv float2 = 32-byte stride); animation is
// done CPU-side by swapping pose vertex buffers, so this shader is static.
// Geometry arrives CCW-from-outside with outward flat normals (the MDL file
// winding is flipped at generation time), matching the opaque pass's
// FrontFace::Ccw back-face culling.
//
//   _NormalMap  the model's active skin (RGBA, palette index 0 opaque).

enable wgpu_binding_array;
#@shader pass=mesh_opaque queue=1000 filter=nearest
#@vertex position float3, normal float3, uv float2

#@prop _BaseColor color [1,1,1,1]
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/material_data.wgsl"

#@prop _NormalMap texture2d white
#include "internal://shaders/inc/texture_set.wgsl"

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) @interpolate(flat) draw_slot: u32,
};

#include "internal://shaders/inc/mesh_clip.wgsl"

// Fixed overhead light (Quake's default alias lighting comes from above).
const LIGHT_DIR: vec3<f32> = normalize(vec3<f32>(0.35, 0.5, 0.79));

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let mu = mesh_mu_slot(draw_slot);
    let world_pos = (mu.model * vec4(in.position, 1.0)).xyz;
    var out: VsOut;
    out.pos = mesh_clip_from_world(mu.view_proj, world_pos, mu.camera_pos);
    out.uv = in.uv;
    out.world_normal = normalize((mu.model * vec4(in.normal, 0.0)).xyz);
    out.draw_slot = draw_slot;
    return out;
}

fn shade(in: VsOut, mat: MaterialData) -> vec4<f32> {
    let albedo = textureSampleLevel(
        u_textures[tex_index(mat.normal_idx)],
        u_sampler,
        in.uv,
        0.0,
    );
    // Hemisphere sky/ground light for readable volume: up-facing faces bright,
    // down/away-facing dim — no shadow map, cheap and stable.
    let n = normalize(in.world_normal);
    let hemis = 0.55 + 0.45 * (n.y * 0.5 + 0.5);
    let diff = max(dot(n, LIGHT_DIR), 0.0);
    let light = hemis * (0.65 + 0.35 * diff);
    let rgb = select(pow((albedo.rgb + 0.055) / 1.055, vec3(2.4)),
        albedo.rgb / 12.92, albedo.rgb <= vec3(0.04045));
    return vec4<f32>(rgb * light, 1.0);
}

#ifdef DEERPUNK_GBUFFER
#include "internal://shaders/inc/gbuffer.wgsl"

@fragment
fn fs_main(in: VsOut) -> GbufferOut {
    let mat = materials[mesh_uniform_slots[in.draw_slot].material_data.x];
    return gbuffer_out(normalize(in.world_normal), 1.0, shade(in, mat).rgb, 0.0);
}
#else
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mat = materials[mesh_uniform_slots[in.draw_slot].material_data.x];
    return shade(in, mat);
}
#endif