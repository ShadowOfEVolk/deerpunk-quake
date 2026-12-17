// Quake map brush shader: baked multi-style lightmaps + fullbright bypass,
// turbulent (*) liquids, and a flag-driven view-relative scrolling sky.
//
// Per-vertex (56-byte stride, all f32):
//   position float3, normal float3, uv float2,
//   ext_float2_0 = LOCAL lightmap sample coords (0..width-1),
//   ext_float4_0 = vec4<f32>(tex_id, face_id, 0, 0).
//
// Data textures (RGBA8, textureLoad; byte = round(v*255)); WGSL texture
// coords are (column = row, id = item id): (row, id).
//   _TexData (mat.data_maps.x), 4 rows per texture:
//     r0 (x_lo,x_hi, y_lo,y_hi) 16-bit atlas rect origin
//     r1 (w_lo,w_hi, h_lo,h_hi) 16-bit rect size (one frame)
//     r2 (n_main, n_alt, 0, flags)  flags bit0 = turbulent, bit1 = sky
//     r3 (frame_main, frame_alt, 0, 0) per-frame indices
//   _FaceData (mat.data_maps.y), 4 rows per face:
//     r0/r1 lightmap block (x,y,w,h) 16-bit, r2 styles RGBA8 (255 = unused),
//     r3 flags: bit0 = alternate animation chain (brush entity frame != 0),
//     bit1 = fullbright (bright/dim light brush effect)
//
//   _BaseMap   sRGB colour atlas; texture `t`'s frame-0 rect in _TexData.
//   _NormalMap light atlas: per-face block, 4 style planes side by side
//              (plane s at block.x + s*w), sampled with u_sampler_linear.
//   _ORMMap    style LUT 256x2: row 0 r = style value stored v/2 (factor =
//              r/255*2); row 1 texel 0 = time as little-endian u32 of
//              seconds*64.
//
// Animated texture frames are packed horizontally contiguous in the atlas
// (main chain, then the alternate chain at x + n_main*w), so frame k of the
// base rect is x + k*w. `define=ALT:q_alttextures` switches every chain to
// its alternate frames live (chains without an alternate keep the main one).
//
// Sky faces (flags bit1) render the sky on the original sky polygon: the
// view direction flattened by a z factor of 3 drives a scrolling sample of
// the SAME rect's two halves — LEFT half is the alpha-hole overlay, RIGHT
// half the opaque base.

enable wgpu_binding_array;

#@shader pass=mesh_opaque queue=1000 filter=nearest define=ALT:q_alttextures
#@vertex position float3, normal float3, uv float2, ext_float2_0 float2, ext_float4_0 float4

#@prop _BaseColor color [1,1,1,1]
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/material_data.wgsl"

#@prop _BaseMap texture2d white
#@prop _NormalMap texture2d white
#@prop _ORMMap texture2d white
#include "internal://shaders/inc/texture_set.wgsl"
#@prop_free _DataMap0 texture2d white
#@prop_free _DataMap1 texture2d white

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) light_uv: vec2<f32>,
    // vec4<f32>(tex_id, face_id, 0, 0)
    @location(4) face_info: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) face_info: vec4<f32>,
    @location(2) world_normal: vec3<f32>,
    @location(3) light_uv: vec2<f32>,
    @location(4) world_pos: vec3<f32>,
    @location(5) @interpolate(flat) draw_slot: u32,
};

#include "internal://shaders/inc/mesh_clip.wgsl"


@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let mu = mesh_mu_slot(draw_slot);
    let world_pos = (mu.model * vec4(in.position, 1.0)).xyz;
    var out: VsOut;
    out.pos = mesh_clip_from_world(mu.view_proj, world_pos, mu.camera_pos);
    out.uv = in.uv;
    out.face_info = in.face_info;
    out.world_normal = normalize((mu.model * vec4(in.normal, 0.0)).xyz);
    out.light_uv = in.light_uv;
    out.world_pos = world_pos;
    out.draw_slot = draw_slot;
    return out;
}

fn b(v: f32) -> u32 { return u32(v * 255.0 + 0.5); }
fn b16(t: vec4<f32>, lo: i32, hi: i32) -> f32 {
    return f32(b(t[lo]) | (b(t[hi]) << 8u));
}

// Atlas rect of texture `tex` (x, y, w, h in atlas pixels).
fn tex_rect(tex: u32, td: texture_2d<f32>) -> vec4<f32> {
    let r0 = textureLoad(td, vec2<u32>(0u, tex), 0u);
    let r1 = textureLoad(td, vec2<u32>(1u, tex), 0u);
    return vec4<f32>(b16(r0, 0, 1), b16(r0, 2, 3), b16(r1, 0, 1), b16(r1, 2, 3));
}

// Seconds encoded in the style LUT (little-endian u32 of seconds*64).
fn map_time(lut: texture_2d<f32>) -> f32 {
    let t = textureLoad(lut, vec2<u32>(0u, 1u), 0u);
    let raw = b(t.r) | (b(t.g) << 8u) | (b(t.b) << 16u) | (b(t.a) << 24u);
    return f32(raw) / 64.0;
}

// Page size of a bound texture (atlas sizes live only on the CPU side).
fn page_of(t: texture_2d<f32>) -> vec2<f32> {
    return vec2<f32>(textureDimensions(t, 0u));
}

// Nearest-texel atlas sample: snap to a texel centre inside `rect`.
fn texel_sample(slot: u32, rect: vec4<f32>, st: vec2<f32>) -> vec4<f32> {
    let t = u_textures[tex_index(slot)];
    let px = rect.xy + floor(fract(st) * rect.zw) + 0.5;
    return textureLoad(t, vec2<i32>(px), 0);
}

// Baked light of one face: sum of the 4 style planes, each weighted by its
// style brightness from the LUT. `luv` are local texel coords 0..w-1; the
// linear sampler does the filtering — no half-texel subtraction here.
fn baked_light(mat: MaterialData, face_id: u32, luv: vec2<f32>, time: f32) -> f32 {
    let fd = u_textures[tex_index(mat.data_maps.y)];
    let b0 = textureLoad(fd, vec2<u32>(0u, face_id), 0u);
    let b1 = textureLoad(fd, vec2<u32>(1u, face_id), 0u);
    let block = vec4<f32>(b16(b0, 0, 1), b16(b0, 2, 3), b16(b1, 0, 1), b16(b1, 2, 3));
    if (block.z < 0.5) { return 0.0; }

    let styles = textureLoad(fd, vec2<u32>(2u, face_id), 0u);
    let lut = u_textures[tex_index(mat.orm_idx)];
    let la = u_textures[tex_index(mat.normal_idx)];
    let page = page_of(la);
    let p = clamp(luv, vec2<f32>(0.0), block.zw - vec2<f32>(1.0));
    var lit = 0.0;
    for (var s = 0; s < 4; s++) {
        let val = textureLoad(lut, vec2<u32>(b(styles[s]), 0u), 0u).r * 2.0;
        if (val > 0.001) {
            let base = vec2<f32>(block.x + f32(s) * block.z, block.y);
            lit += val * textureSampleLevel(la, u_sampler_linear, (base + p + 0.5) / page, 0.0).r;
        }
    }
    return min(lit, 1.0);
}

// Colour of one world face: animated-frame atlas sample lit by the baked
// multi-style lightmap, with fullbright texels (alpha 255) bypassing it.
// Turbulent faces warp their texcoords over time and stay unlit (classic
// liquid look; * faces carry no lightmap anyway).
fn surface_color(face_info: vec4<f32>, uv: vec2<f32>, luv: vec2<f32>, time: f32, mat: MaterialData) -> vec4<f32> {
    let tex_id = u32(face_info.x);
    let face_id = u32(face_info.y);
    let td = u_textures[tex_index(mat.data_maps.x)];
    let rect = tex_rect(tex_id, td);
    let meta2 = textureLoad(td, vec2<u32>(2u, tex_id), 0u);
    let frames = textureLoad(td, vec2<u32>(3u, tex_id), 0u);
    // Per-face flags from _FaceData row 3 (set per-brush by `sync_brushes`).
    let face_flags = b(textureLoad(u_textures[tex_index(mat.data_maps.y)], vec2<u32>(3u, face_id), 0u).r);

    // Animated frame selection (frame indices come from the CPU each frame).
    var n_main = f32(b(meta2.x));
    var f_main = f32(b(frames.x));
    let f_alt = f32(b(frames.y));
    // Without the global `q_alttextures` toggle, only faces flagged by their
    // brush entity's frame switch to the alternate chain.
#ifdef ALT
    if (b(meta2.y) > 0u) {
        f_main = n_main + f_alt;
    }
#else
    if (b(meta2.y) > 0u && (face_flags & 1u) != 0u) {
        f_main = n_main + f_alt;
    }
#endif
    let frect = vec4<f32>(rect.x + f_main * rect.z, rect.y, rect.z, rect.w);

    if ((b(meta2.w) & 1u) != 0u) {
        // Turbulent liquid: seam-free sin warp (integer 2π over the tile),
        // unlit.
        let warp = vec2<f32>(
            sin(uv.y * 12.566371 + time * 2.0),
            sin(uv.x * 12.566371 + time * 2.6),
        ) * 0.0625;
        let tex = texel_sample(mat.albedo_idx, frect, uv + warp);
        return vec4<f32>(tex.rgb, 1.0);
    }

    let tex = texel_sample(mat.albedo_idx, frect, uv);
    let lit = baked_light(mat, face_id, luv, time);
    let shaded = tex.rgb * (lit * 2.0);
    let fb = max(tex.a, f32((face_flags & 2u) >> 1u));
    return vec4<f32>(mix(shaded, tex.rgb, fb), 1.0);
}

// View-relative sky ON the sky polygon itself (not a dome): the eye
// direction, flattened with a z factor of 3, yields scrolling tile coords.
// The SAME rect holds two halves: RIGHT half = opaque base, LEFT half =
// overlay with palette-0 alpha holes composited over it.
fn sky_color(face_info: vec4<f32>, eye_dir: vec3<f32>, time: f32, mat: MaterialData) -> vec4<f32> {
    let td = u_textures[tex_index(mat.data_maps.x)];
    let rect = tex_rect(u32(face_info.x), td);
    let st = normalize(vec3<f32>(eye_dir.xy, eye_dir.z * 3.0)).xy * 2.953125;

    let half_w = rect.z * 0.5;
    let base = texel_sample(mat.albedo_idx,
                            vec4<f32>(rect.x + half_w, rect.y, half_w, rect.w),
                            st + vec2<f32>(time * 0.03, time * 0.015));
    let over = texel_sample(mat.albedo_idx,
                            vec4<f32>(rect.x, rect.y, half_w, rect.w),
                            st + vec2<f32>(time * 0.06, time * 0.03));
    return vec4<f32>(mix(base.rgb, over.rgb, over.a), 1.0);
}

fn shade(in: VsOut, mat: MaterialData) -> vec4<f32> {
    let td = u_textures[tex_index(mat.data_maps.x)];
    let flags = b(textureLoad(td, vec2<u32>(2u, u32(in.face_info.x)), 0u).w);
    let time = map_time(u_textures[tex_index(mat.orm_idx)]);
    if ((flags & 2u) != 0u) {
        let eye = normalize(in.world_pos - mesh_mu_slot(in.draw_slot).camera_pos);
        return sky_color(in.face_info, eye, time, mat);
    }
    return surface_color(in.face_info, in.uv, in.light_uv, time, mat);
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
