// HUD/menu overlay: one fullscreen quad, vertex positions already in NDC.
// The CPU composites the whole 320x200 HUD page (RGBA) into the `_NormalMap`
// texture; this shader just samples it. Alpha from the page keeps transparent
// texels out (pass=mesh_transparent blends, no depth write).

enable wgpu_binding_array;

#@shader pass=mesh_transparent queue=100000 filter=nearest
#@vertex position float3, uv float2

#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/material_data.wgsl"

#@prop _NormalMap texture2d white
#include "internal://shaders/inc/texture_set.wgsl"

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) draw_slot: u32,
};

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    var out: VsOut;
    // Vertices come pre-projected (NDC -1..1); bypass the per-draw transform.
    out.pos = vec4<f32>(in.position, 1.0);
    out.uv = in.uv;
    out.draw_slot = draw_slot;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mat = materials[mesh_uniform_slots[in.draw_slot].material_data.x];
    // The dynamic HUD bypasses BC compression via a linear RGBA8 upload.
    let tex = sample_albedo_lod(mat.normal_idx, in.uv, 0.0);
    let rgb = select(pow((tex.rgb + 0.055) / 1.055, vec3(2.4)),
                     tex.rgb / 12.92, tex.rgb <= vec3(0.04045));
    return vec4(rgb, tex.a);
}
