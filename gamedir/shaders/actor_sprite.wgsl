// Camera-facing sprites and particle quads. 32-byte stride
// (position float3, normal float3, uv float2 = the engine's quad layout).
//
//   _NormalMap  one sprite frame (RGBA; palette index 0 already baked to
//             alpha 0), transparent pass.
//   _BaseColor  xy = frame dimensions in world units, multiplied with the
//             transform scale (default [1,1,1,1] keeps unit quads for FX).

enable wgpu_binding_array;
#@shader pass=mesh_transparent queue=2000 filter=nearest cull=none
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
    @location(1) @interpolate(flat) draw_slot: u32,
};

#include "internal://shaders/inc/mesh_clip.wgsl"

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let mu = mesh_mu_slot(draw_slot);
    let axes = transpose(mu.view_proj);
    // Frame dimensions come from the material (_BaseColor.xy), so the
    // renderer never needs a transform write for sprite sizing.
    let dims = materials[mesh_uniform_slots[draw_slot].material_data.x].color.xy;
    let world_pos = mu.model[3].xyz
        + normalize(axes[0].xyz) * in.position.x * length(mu.model[0].xyz) * dims.x
        + normalize(axes[1].xyz) * in.position.y * length(mu.model[1].xyz) * dims.y;
    var out: VsOut;
    out.pos = mesh_clip_from_world(mu.view_proj, world_pos, mu.camera_pos);
    out.uv = in.uv;
    out.draw_slot = draw_slot;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mat = materials[mesh_uniform_slots[in.draw_slot].material_data.x];
    let tex = textureSample(
        u_textures[tex_index(mat.normal_idx)],
        u_sampler,
        in.uv,
    );
    let rgb = select(pow((tex.rgb + 0.055) / 1.055, vec3(2.4)),
        tex.rgb / 12.92, tex.rgb <= vec3(0.04045));
    return vec4<f32>(rgb, tex.a);
}