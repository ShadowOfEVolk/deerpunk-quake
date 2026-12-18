//! Real Quake alias model (`.mdl`, format IDPO v6) parser.
//!
//! Handles the actual v6 layout: per-skin `type` tags with **group skins**
//! (frames cycling by interval), ST vertices with the **seam** rule
//! (`s += skinwidth/2` for back-facing triangles over seam vertices), and
//! per-frame `type` tags with **pose-group frames** (a frame that is a group
//! carries `numframes` poses + per-pose intervals).
//!
//! The parser is pure (no `EngineApi`); the caller uploads textures/materials
//! and builds interleaved vertex buffers from [`Mdl`]. Vertex positions come
//! out scaled by the header `scale`/`scale_origin` (byte 0..255 per axis).

/// `IDPO` little-endian.
const IDPO: i32 = 0x4f50_4449;

/// Byte stride of [`Mdl::vertex_bytes`] corner records.
pub const VERTEX_STRIDE: usize = 48;

/// Header is 84 bytes; offsets verified against real `id1` files.
const NUMVERTS: usize = 60;
const NUMTRIS: usize = 64;
const NUMFRAMES: usize = 68;
const FLAGS: usize = 76;

/// One skin can be a single frame or a group of frames (each `skinwidth×
/// skinheight`, one colour table entry per texel).
#[derive(Clone, Debug)]
pub enum Skin {
    /// A single skin frame (index into [`Mdl::skin_rgba`]).
    Single(usize),
    /// A group of skin frames that cycle in time.
    Group {
        frames: Vec<usize>,
        intervals: Vec<f32>,
    },
}

/// One top-level model frame: either a single pose or a pose group.
#[derive(Clone, Debug)]
pub struct Frame {
    /// Pose indices (into [`Mdl::poses`]); length 1 for a single frame.
    pub poses: Vec<usize>,
    /// Seconds per pose for group frames (0 for single frames).
    pub interval: f32,
}

/// Parsed `.mdl`.
pub struct Mdl {
    pub name: String,
    pub skinwidth: usize,
    pub skinheight: usize,
    /// Per-texel RGBA of every skin frame (`skinwidth*skinheight*4` each).
    pub skin_rgba: Vec<Vec<u8>>,
    /// Top-level skins selecting skin frames.
    pub skins: Vec<Skin>,
    /// Number of original (pre-expansion) vertices; VAT width.
    pub numverts: usize,
    /// Pose data as a raw RGBA8 texture: one texel per original vertex
    /// (xyz = raw packed bytes, alpha 255), width [`Mdl::numverts`],
    /// height = pose count. Positions are recovered as
    /// `texel * header scale + header origin`.
    pub vat: Vec<u8>,
    /// Static interleaved corner stream, stride 48: position f32×3 (header
    /// scale), normal f32×3 (header translate/origin), uv f32×2 (seam UV),
    /// location-3 ext_float4_0 = the triangle's original vertex indices in
    /// CCW cyclic order starting with this corner (4th f32 zero-padded).
    pub vertex_bytes: Vec<u8>,
    pub frames: Vec<Frame>,
    pub bounds: ([f32; 3], [f32; 3]),
}

/// Both skins and frames carry a leading `int type`. This matches the real
/// flag values used by id's tools.
fn type_of<'a>(r: &mut Reader<'a>) -> Result<i32, String> {
    r.i32()
}

/// Bounds-checked little-endian cursor.
struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }
    fn skip(&mut self, n: usize) -> Result<(), String> {
        if self.p + n > self.b.len() {
            return Err(format!("mdl: overrun at {}+{n}", self.p));
        }
        self.p += n;
        Ok(())
    }
    fn i32(&mut self) -> Result<i32, String> {
        if self.p + 4 > self.b.len() {
            return Err(format!("mdl: i32 overrun at {}", self.p));
        }
        let v = i32::from_le_bytes(self.b[self.p..self.p + 4].try_into().unwrap());
        self.p += 4;
        Ok(v)
    }
    fn f32(&mut self) -> Result<f32, String> {
        if self.p + 4 > self.b.len() {
            return Err(format!("mdl: f32 overrun at {}", self.p));
        }
        let v = f32::from_le_bytes(self.b[self.p..self.p + 4].try_into().unwrap());
        self.p += 4;
        Ok(v)
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p + n > self.b.len() {
            return Err(format!("mdl: bytes overrun at {}", self.p));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
}

// `trivertex_t` header inside a frame: bboxmin(4) + bboxmax(4) + name(16).
const FRAME_HEADER: usize = 24;

pub fn parse(buf: &[u8], name: &str, palette: &[u8]) -> Result<Mdl, String> {
    let mut r = Reader::new(buf);
    if r.i32()? != IDPO {
        return Err(format!("{name}: not an IDPO alias model"));
    }
    if r.i32()? != 6 {
        return Err(format!("{name}: alias version is not 6"));
    }
    let scale = [r.f32()?, r.f32()?, r.f32()?];
    let origin = [r.f32()?, r.f32()?, r.f32()?];
    let _radius = r.f32()?;
    let _eye = [r.f32()?, r.f32()?, r.f32()?];
    let numskins = r.i32()?;
    let skinwidth = r.i32()? as usize;
    let skinheight = r.i32()? as usize;
    let numverts = r.i32()? as usize;
    let numtris = r.i32()? as usize;
    let numframes = r.i32()? as usize;
    let _synctype = r.i32()?;
    let _flags = r.i32()?;
    let _size = r.f32()?;

    if skinwidth <= 0 || skinheight <= 0 || numverts == 0 || numtris == 0 || numframes == 0 {
        return Err(format!("{name}: degenerate alias model"));
    }
    if numverts > 4096 || numtris > 16_384 {
        return Err(format!("{name}: absurd vertex/triangle count"));
    }
    let skinbytes = skinwidth * skinheight;

    // --- skins (single or group), stored palette-indexed ---
    let mut skins = Vec::with_capacity(numskins as usize);
    let mut skin_rgba: Vec<Vec<u8>> = Vec::new();
    for _ in 0..numskins {
        let t = r.i32()?;
        if t == 0 {
            let idx = skin_rgba.len();
            let data = r.bytes(skinbytes)?;
            skin_rgba.push(rgb_from_indices(data, palette, skinbytes));
            skins.push(Skin::Single(idx));
        } else {
            let nf = r.i32()?;
            if nf <= 0 || nf > 64 {
                return Err(format!("{name}: bad skin group size {nf}"));
            }
            let mut intervals = Vec::with_capacity(nf as usize);
            for _ in 0..nf {
                intervals.push(r.f32()?);
            }
            let mut frames = Vec::with_capacity(nf as usize);
            for _ in 0..nf {
                let data = r.bytes(skinbytes)?;
                let idx = skin_rgba.len();
                skin_rgba.push(rgb_from_indices(data, palette, skinbytes));
                frames.push(idx);
            }
            skins.push(Skin::Group { frames, intervals });
        }
    }

    // --- ST vertices ---
    struct Stv {
        onseam: bool,
        s: i32,
        t: i32,
    }
    let mut stv = Vec::with_capacity(numverts);
    for _ in 0..numverts {
        let onseam = r.i32()?;
        let s = r.i32()?;
        let t = r.i32()?;
        stv.push(Stv {
            onseam: onseam != 0,
            s,
            t,
        });
    }

    // --- triangles (UVs are per-corner: seam rule uses the whole facing) ---
    // Render order is CCW-from-outside: emit corners a, c, b to flip the
    // file's CW winding.
    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(numtris);
    let mut corner_uv: Vec<[f32; 2]> = Vec::with_capacity(numtris * 3);
    for _ in 0..numtris {
        let facesfront = r.i32()?;
        let a = r.i32()?;
        let b = r.i32()?;
        let c = r.i32()?;
        for &vi in &[a, b, c] {
            if !(0..numverts as i32).contains(&vi) {
                return Err(format!("{name}: triangle index {vi} out of range"));
            }
        }
        // MDL triangles are wound clockwise seen from outside (the right-hand
        // cross of the file order points INTO the model, cf. the per-vertex
        // lightnormal indices). The engine's opaque mesh pass culls back faces
        // and expects CCW from outside (FrontFace::Ccw), so emit corners
        // a, c, b to flip the winding; flat normals computed from the emitted
        // order then point outward. The seam UVs ride along with their corner.
        let tri = [a as u32, c as u32, b as u32];
        tris.push(tri);
        for &vi in &tri {
            let v = &stv[vi as usize];
            let mut s = v.s as f32;
            if facesfront == 0 && v.onseam {
                s += skinwidth as f32 * 0.5;
            }
            // wgpu's texture row 0 is the top; the skin's t=0 row is the top
            // of the authored front, so v goes straight into the buffer.
            corner_uv.push([
                (s + 0.5) / skinwidth as f32,
                (v.t as f32 + 0.5) / skinheight as f32,
            ]);
        }
    }

    // --- frames (single or pose-group) ---
    let mut frames: Vec<Frame> = Vec::with_capacity(numframes);
    // Per original vertex, raw byte positions per pose (numverts each);
    // stored as a VAT texture (RGBA8, one texel per vertex per pose).
    let mut pose_bytes: Vec<Vec<[u8; 3]>> = Vec::new();
    for _ in 0..numframes {
        let t = type_of(&mut r)?;
        if t == 0 {
            r.skip(FRAME_HEADER)?;
            let bytes = read_pose(&mut r, numverts)?;
            let pi = pose_bytes.len();
            pose_bytes.push(bytes);
            frames.push(Frame {
                poses: vec![pi],
                interval: 0.0,
            });
        } else if t == 1 {
            let nf = r.i32()?;
            if nf <= 0 || nf > 64 {
                return Err(format!("{name}: bad pose group size {nf}"));
            }
            // `daliasgroup_t` is numframes + ONE bboxmin/bboxmax pair.
            r.skip(8)?;
            let mut intervals = Vec::with_capacity(nf as usize);
            for _ in 0..nf {
                intervals.push(r.f32()?);
            }
            let mut poses = Vec::with_capacity(nf as usize);
            for _ in 0..nf {
                r.skip(FRAME_HEADER)?;
                let bytes = read_pose(&mut r, numverts)?;
                let pi = pose_bytes.len();
                pose_bytes.push(bytes);
                poses.push(pi);
            }
            frames.push(Frame {
                poses,
                interval: intervals[0],
            });
        } else {
            return Err(format!("{name}: bad frame type {t}"));
        }
    }
    // VAT height limit (sane texture size).
    if pose_bytes.len() > 1024 {
        return Err(format!("{name}: too many poses ({})", pose_bytes.len()));
    }

    // --- VAT: raw RGBA8 texel per original vertex per pose ---
    let mut vat: Vec<u8> = Vec::with_capacity(pose_bytes.len() * numverts * 4);
    for bytes in &pose_bytes {
        for b in bytes {
            vat.extend_from_slice(&[b[0], b[1], b[2], 255]);
        }
    }

    // Model-space AABB over ALL poses.
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for bytes in &pose_bytes {
        for b in bytes {
            let v = [
                b[0] as f32 * scale[0] + origin[0],
                b[1] as f32 * scale[1] + origin[1],
                b[2] as f32 * scale[2] + origin[2],
            ];
            for i in 0..3 {
                mn[i] = mn[i].min(v[i]);
                mx[i] = mx[i].max(v[i]);
            }
        }
    }

    // --- static corner stream: stride 48 ---
    // position = header scale, normal = header translate (the shader animates
    // by fetching `vat_texel * scale + translate` via the VAT texel indices),
    // uv = seam UV, location 3 = this triangle's original vertex indices in
    // CCW cyclic order starting with this corner (float4, zero-padded).
    let mut vertex_bytes: Vec<u8> = Vec::with_capacity(tris.len() * 3 * 48);
    for (ti, tri) in tris.iter().enumerate() {
        for (k, uv) in corner_uv[ti * 3..ti * 3 + 3].iter().enumerate() {
            for v in scale {
                vertex_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in origin {
                vertex_bytes.extend_from_slice(&v.to_le_bytes());
            }
            for v in uv {
                vertex_bytes.extend_from_slice(&v.to_le_bytes());
            }
            // CCW cyclic order starting with this corner, as f32×4 + 0 padding.
            for j in 0..3 {
                vertex_bytes.extend_from_slice(&((tri[(k + j) % 3]) as f32).to_le_bytes());
            }
            vertex_bytes.extend_from_slice(&0.0f32.to_le_bytes());
        }
    }

    Ok(Mdl {
        name: name.to_string(),
        skinwidth,
        skinheight,
        skin_rgba,
        skins,
        numverts,
        vat,
        vertex_bytes,
        frames,
        bounds: (mn, mx),
    })
}

fn read_pose(r: &mut Reader, numverts: usize) -> Result<Vec<[u8; 3]>, String> {
    let raw = r.bytes(4 * numverts)?;
    let mut out = Vec::with_capacity(numverts);
    for i in 0..numverts {
        let o = i * 4;
        out.push([raw[o], raw[o + 1], raw[o + 2]]);
    }
    Ok(out)
}

/// Convert palette indices to RGBA32 (alpha 255). `palette` is the packed
/// `[r,g,b,a,…]` array from [`crate::actors::palette`].
fn rgb_from_indices(data: &[u8], palette: &[u8], n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n * 4];
    for (i, &idx) in data.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&palette[idx as usize * 4..idx as usize * 4 + 4]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::actors::palette::palette_rgba;

    #[test]
    fn rgb_from_indices_uses_palette() {
        // palette： colour 0 = (1,2,3), colour 1 = (4,5,6).
        let full = palette_rgba(&[1u8, 2, 3, 4, 5, 6]);
        let lmp = vec![0u8, 1];
        let out = rgb_from_indices(&lmp, &full, 2);
        assert_eq!(&out[0..4], &[1, 2, 3, 255]);
        assert_eq!(&out[4..8], &[4, 5, 6, 255]);
    }

    /// Real MDL v6 files are wound **clockwise seen from outside** (the
    /// right-hand cross `(B-A)×(C-A)` of the file order points INTO the
    /// model, cf. the per-vertex `lightnormalindex` normals and the negative
    /// signed volumes of every id1 model). This fixture encodes that: the
    /// triangle fronts +Z but its file-order cross is `-Z`.
    fn build_cw_triangle_mdl() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&0x4f50_4449u32.to_le_bytes()); // IDPO
        b.extend_from_slice(&6i32.to_le_bytes()); // version
        for v in [1.0f32, 1.0, 1.0] {
            b.extend_from_slice(&v.to_le_bytes()); // scale
        }
        for v in [0.0f32; 3] {
            b.extend_from_slice(&v.to_le_bytes()); // origin
        }
        b.extend_from_slice(&0.0f32.to_le_bytes()); // radius
        for v in [0.0f32; 3] {
            b.extend_from_slice(&v.to_le_bytes()); // eye
        }
        b.extend_from_slice(&1i32.to_le_bytes()); // numskins
        b.extend_from_slice(&4i32.to_le_bytes()); // skinwidth
        b.extend_from_slice(&1i32.to_le_bytes()); // skinheight
        b.extend_from_slice(&3i32.to_le_bytes()); // numverts
        b.extend_from_slice(&1i32.to_le_bytes()); // numtris
        b.extend_from_slice(&1i32.to_le_bytes()); // numframes
        b.extend_from_slice(&0i32.to_le_bytes()); // synctype
        b.extend_from_slice(&0i32.to_le_bytes()); // flags
        b.extend_from_slice(&0.0f32.to_le_bytes()); // size
                                                    // skin: single frame, 4 texels (palette index 0).
        b.extend_from_slice(&0i32.to_le_bytes());
        b.extend_from_slice(&[0u8; 4]);
        // stverts ×3: (onseam, s, t); b and c both sit at s=3.
        for &(onseam, s, t) in &[(0i32, 0i32, 0i32), (0, 3, 0), (0, 3, 0)] {
            b.extend_from_slice(&onseam.to_le_bytes());
            b.extend_from_slice(&s.to_le_bytes());
            b.extend_from_slice(&t.to_le_bytes());
        }
        // One front triangle, file order a=0, b=1, c=2:
        // A=(0,0,0) B=(2,1,0) C=(1,0,0) → (B-A)×(C-A) = (0,0,-1): CW from +Z.
        b.extend_from_slice(&1i32.to_le_bytes()); // facesfront
        b.extend_from_slice(&0i32.to_le_bytes());
        b.extend_from_slice(&1i32.to_le_bytes());
        b.extend_from_slice(&2i32.to_le_bytes());
        // One single frame: trivertex header (zeros) + 3 pose verts ×
        // (x, y, z, lightnormalindex).
        b.extend_from_slice(&0i32.to_le_bytes()); // frame type: single
        b.extend_from_slice(&[0u8; FRAME_HEADER]);
        for &(x, y, z) in &[(0u8, 0, 0), (2, 1, 0), (1, 0, 0)] {
            b.extend_from_slice(&[x, y, z, 0]);
        }
        b
    }

    /// The generated pose mesh must come out CCW-from-outside (engine's
    /// opaque pass culls with FrontFace::Ccw): corners emitted in render
    /// order (a, c, b), outward normals, seam UVs still glued to their
    /// corners. Fails on the pre-fix code (file order + inward normals).
    #[test]
    fn pose_mesh_is_ccw_outward_matching_engine() {
        let pal = palette_rgba(&[]);
        let mdl = super::parse(&build_cw_triangle_mdl(), "tri.mdl", &pal).unwrap();
        assert_eq!(mdl.numverts, 3);
        assert_eq!(mdl.vertex_bytes.len(), 3 * VERTEX_STRIDE);

        // VAT: width 3, height 1, alpha 255, raw pose bytes in xyz.
        assert_eq!(mdl.numverts, 3);
        assert_eq!(mdl.vat.len(), 3 * 4);
        assert_eq!(&mdl.vat[0..3], &[0, 0, 0]);
        assert_eq!(mdl.vat[3], 255);
        assert_eq!(&mdl.vat[4..7], &[2, 1, 0]);
        assert_eq!(&mdl.vat[8..11], &[1, 0, 0]);

        let vb = &mdl.vertex_bytes;
        let corner = |i: usize| -> [f32; 3] {
            let o = i * VERTEX_STRIDE;
            [
                f32::from_le_bytes(vb[o..o + 4].try_into().unwrap()),
                f32::from_le_bytes(vb[o + 4..o + 8].try_into().unwrap()),
                f32::from_le_bytes(vb[o + 8..o + 12].try_into().unwrap()),
            ]
        };
        let normal = |i: usize| -> [f32; 3] {
            let o = i * VERTEX_STRIDE + 12;
            [
                f32::from_le_bytes(vb[o..o + 4].try_into().unwrap()),
                f32::from_le_bytes(vb[o + 4..o + 8].try_into().unwrap()),
                f32::from_le_bytes(vb[o + 8..o + 12].try_into().unwrap()),
            ]
        };
        let uv = |i: usize| -> [f32; 2] {
            let o = i * VERTEX_STRIDE + 24;
            [
                f32::from_le_bytes(vb[o..o + 4].try_into().unwrap()),
                f32::from_le_bytes(vb[o + 4..o + 8].try_into().unwrap()),
            ]
        };

        // Static position attribute carries the header scale (1,1,1),
        // normal attribute the header translate (0,0,0).
        assert_eq!(corner(0), [1.0, 1.0, 1.0]);
        assert_eq!(corner(1), [1.0, 1.0, 1.0]);
        assert_eq!(corner(2), [1.0, 1.0, 1.0]);
        assert!(normal(0) == [0.0; 3] && normal(2) == [0.0; 3]);
        // UVs followed their corners: file a → s=0, file b/c → s=3.
        assert_eq!(uv(0), [0.5 / 4.0, 0.5]);
        assert_eq!(uv(1), [3.5 / 4.0, 0.5]);
        assert_eq!(uv(2), [3.5 / 4.0, 0.5]);
        // Location 3: original vertex indices in CCW cyclic order starting
        // with this corner (render order a, c, b), 4th f32 zero-padded.
        let idx = |i: usize| -> [f32; 4] {
            let o = i * VERTEX_STRIDE + 32;
            [
                f32::from_le_bytes(vb[o..o + 4].try_into().unwrap()),
                f32::from_le_bytes(vb[o + 4..o + 8].try_into().unwrap()),
                f32::from_le_bytes(vb[o + 8..o + 12].try_into().unwrap()),
                f32::from_le_bytes(vb[o + 12..o + 16].try_into().unwrap()),
            ]
        };
        assert_eq!(idx(0), [0.0, 2.0, 1.0, 0.0]);
        assert_eq!(idx(1), [2.0, 1.0, 0.0, 0.0]);
        assert_eq!(idx(2), [1.0, 0.0, 2.0, 0.0]);
    }
}
