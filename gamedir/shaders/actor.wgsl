// MDL v6: _NormalMap is the skin, _ORMMap stores original XYZ bytes
// indexed by vertex and pose. The material color's x component is a linear
// pixel index (width 256) into _DataMap0 (RGBA8, byte = round(v*255)):
//   R = previous pose low byte, G = target pose low byte,
//   B = prev pose high 2 bits | (target high 2 bits << 2),
//   A = blend weight 0..1 (0 or 1 = blend complete, single VAT read).

enable wgpu_binding_array;
#@shader pass=mesh_opaque queue=1000 filter=nearest
#@vertex position float3, normal float3, uv float2, ext_float4_0 float4

#@prop _BaseColor color [1,1,1,1]
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/material_data.wgsl"

#@prop _NormalMap texture2d white
#@prop _ORMMap texture2d white
#include "internal://shaders/inc/texture_set.wgsl"
#@prop_free _DataMap0 texture2d white

struct VsIn {
    @location(0) scale: vec3<f32>,
    @location(1) translate: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) corners: vec4<f32>,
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
    let mat = materials[mesh_uniform_slots[draw_slot].material_data.x];
    let vat = u_textures[tex_index(mat.orm_idx)];
    let ctrl = textureLoad(
        u_textures[tex_index(mat.data_maps.x)],
        vec2<u32>(u32(mat.color.x) % 256u, u32(mat.color.x) / 256u), 0);
    let cb = round(ctrl * 255.0);
    let poses = vec2<u32>(u32(cb.x) | (u32(cb.z) & 3u) << 8u,
                          u32(cb.y) | (u32(cb.z) >> 2u) << 8u);
    let w = cb.w / 255.0;
    // Completed blends (w == 0 or 1) read only the active pose row.
    let partial = w > 0.0 && w < 1.0;
    let row0 = select(poses.x, poses.y, w >= 1.0);
    let ids = vec3<u32>(in.corners.xyz);
    let p0 = round(textureLoad(vat, vec2(ids.x, row0), 0).xyz * 255.0);
    let p1 = round(textureLoad(vat, vec2(ids.y, row0), 0).xyz * 255.0);
    let p2 = round(textureLoad(vat, vec2(ids.z, row0), 0).xyz * 255.0);
    var a = p0; var b = p1; var c = p2;
    if (partial) {
        a = mix(a, round(textureLoad(vat, vec2(ids.x, poses.y), 0).xyz * 255.0), w);
        b = mix(b, round(textureLoad(vat, vec2(ids.y, poses.y), 0).xyz * 255.0), w);
        c = mix(c, round(textureLoad(vat, vec2(ids.z, poses.y), 0).xyz * 255.0), w);
    }
    let position = a * in.scale + in.translate;
    let normal = cross((b - a) * in.scale, (c - a) * in.scale);
    let world_pos = (mu.model * vec4(position, 1.0)).xyz;
    var out: VsOut;
    out.pos = mesh_clip_from_world(mu.view_proj, world_pos, mu.camera_pos);
    out.uv = in.uv;
    out.world_normal = normalize((mu.model * vec4(normal, 0.0)).xyz);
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