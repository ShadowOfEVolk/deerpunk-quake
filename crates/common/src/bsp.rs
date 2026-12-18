//! Standalone safe BSP29 (Quake 1) map parser. std only, no unsafe.

#[derive(Debug, Clone)]
pub struct Texture {
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// RGBA8. Alpha: 255 for palette indices >= 224 (fullbright), else 0;
    /// sky textures instead 255 everywhere except index 0 (front layer transparency).
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    /// Lightmap coords in LOCAL sample units (0..width-1), no half-pixel offset.
    /// [0, 0] when the face has no light data.
    pub light_uv: [f32; 2],
}

/// Face lightmap: `width * height` samples per style plane, planes contiguous in
/// `samples` in `styles` order (terminated at the first 255 style).
#[derive(Debug, Clone)]
pub struct FaceLight {
    pub width: usize,
    pub height: usize,
    pub styles: [u8; 4],
    pub samples: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct Surface {
    pub texture: usize,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// Index into `Map::models`.
    pub model: usize,
    /// 0-based leaf index of the leaf that marks this face (world model faces,
    /// from marksurfaces; node-split faces resolved by walking the tree).
    /// `usize::MAX` = not leaf-tagged (brush models): always draw.
    pub leaf: usize,
    /// Parsed lightmap; `None` for special texinfo flags, missing data, or no styles.
    pub light: Option<FaceLight>,
}

#[derive(Debug, Clone)]
pub struct Model {
    pub mins: [f32; 3],
    pub maxs: [f32; 3],
    pub origin: [f32; 3],
    /// Head nodes for hulls 0..4; negative values are absent hulls.
    pub headnodes: [i32; 4],
    pub first_face: usize,
    pub num_faces: usize,
    /// True when a brush entity with a `trigger_*` classname references this model;
    /// such surfaces must not be rendered.
    pub trigger: bool,
}

#[derive(Debug, Clone)]
pub struct Leaf {
    pub contents: i32,
    pub mins: [i16; 3],
    pub maxs: [i16; 3],
    /// Decompressed PVS row, one bit per leaf; `None` when the leaf has no vis data.
    pub vis_row: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub plane: usize,
    /// children[0] = front, children[1] = back; >= 0 indexes `nodes`,
    /// negative encodes leaf as `!child` (i.e. `-child - 1`).
    pub children: [i32; 2],
    pub first_face: usize,
    pub num_faces: usize,
}

#[derive(Debug, Clone)]
pub struct Plane {
    pub normal: [f32; 3],
    pub dist: f32,
}

#[derive(Debug, Clone)]
pub struct ClipNode {
    pub plane: usize,
    /// >= 0 indexes `clipnodes`; negative is a hull contents value.
    pub children: [i32; 2],
}

#[derive(Debug, Clone)]
pub struct Map {
    pub spawn: [f32; 3],
    /// Yaw in degrees.
    pub yaw: f32,
    pub surfaces: Vec<Surface>,
    pub textures: Vec<Texture>,
    pub models: Vec<Model>,
    pub nodes: Vec<Node>,
    pub leafs: Vec<Leaf>,
    pub planes: Vec<Plane>,
    pub clipnodes: Vec<ClipNode>,
    pub entities: Vec<Vec<(String, String)>>,
}

pub const CONTENTS_EMPTY: i32 = -1;
pub const CONTENTS_SOLID: i32 = -2;
pub const CONTENTS_WATER: i32 = -3;
pub const CONTENTS_SLIME: i32 = -4;
pub const CONTENTS_LAVA: i32 = -5;
pub const CONTENTS_SKY: i32 = -6;

const LUMP_ENTITIES: usize = 0;
const LUMP_PLANES: usize = 1;
const LUMP_TEXTURES: usize = 2;
const LUMP_VERTEXES: usize = 3;
const LUMP_VISIBILITY: usize = 4;
const LUMP_NODES: usize = 5;
const LUMP_TEXINFO: usize = 6;
const LUMP_FACES: usize = 7;
const LUMP_LIGHTING: usize = 8;
const LUMP_CLIPNODES: usize = 9;
const LUMP_LEAFS: usize = 10;
const LUMP_MARKSURFS: usize = 11;
const LUMP_EDGES: usize = 12;
const LUMP_SURFEDGES: usize = 13;
const LUMP_MODELS: usize = 14;

#[derive(Clone, Copy)]
struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn u32(&self, off: usize) -> Result<u32, String> {
        let b = self
            .bytes
            .get(off..off + 4)
            .ok_or_else(|| "out of range read".to_string())?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn i32(&self, off: usize) -> Result<i32, String> {
        Ok(self.u32(off)? as i32)
    }
    fn u16(&self, off: usize) -> Result<u16, String> {
        let b = self
            .bytes
            .get(off..off + 2)
            .ok_or_else(|| "out of range read".to_string())?;
        Ok(u16::from_le_bytes(b.try_into().unwrap()))
    }
    fn i16(&self, off: usize) -> Result<i16, String> {
        Ok(self.u16(off)? as i16)
    }
    fn f32(&self, off: usize) -> Result<f32, String> {
        Ok(f32::from_bits(self.u32(off)?))
    }
    fn slice(&self, off: usize, len: usize) -> Result<&'a [u8], String> {
        self.bytes
            .get(off..off + len)
            .ok_or_else(|| "out of range read".to_string())
    }
    fn f32x3(&self, off: usize) -> Result<[f32; 3], String> {
        Ok([self.f32(off)?, self.f32(off + 4)?, self.f32(off + 8)?])
    }
}

impl Map {
    /// Parse a BSP29 map with the given 256-entry RGB palette (768 bytes).
    pub fn parse(bytes: &[u8], palette: &[u8]) -> Result<Self, String> {
        if palette.len() != 768 {
            return Err(format!("palette must be 768 bytes, got {}", palette.len()));
        }
        let r = Reader { bytes };
        if r.i32(0)? != 29 {
            return Err(format!("not a BSP29 map (version {})", r.i32(0)?));
        }
        let mut lumps = [(0usize, 0usize); 15];
        for i in 0..15 {
            let (o, s) = (r.i32(4 + i * 8)?, r.i32(8 + i * 8)?);
            if o < 0 || s < 0 || o as usize + s as usize > bytes.len() {
                return Err(format!("lump {i} out of range"));
            }
            lumps[i] = (o as usize, s as usize);
        }
        let lump = |i: usize| &bytes[lumps[i].0..lumps[i].0 + lumps[i].1];

        let planes = Self::parse_planes(r, lumps[LUMP_PLANES])?;
        let textures = Self::parse_textures(r, lumps[LUMP_TEXTURES], palette)?;
        let nodes = Self::parse_nodes(r, lumps[LUMP_NODES])?;
        let leafs = Self::parse_leafs(r, lumps[LUMP_LEAFS], lump(LUMP_VISIBILITY))?;
        let mut clipnodes = Self::parse_clipnodes(r, lumps[LUMP_CLIPNODES], nodes.len())?;
        let mut models = Self::parse_models(r, lumps[LUMP_MODELS])?;
        // BSP29 stores the point hull in the render tree. Normalize it once
        // so both movement contexts trace the same floor for edge friction.
        let base = clipnodes.len() as i32;
        for node in &nodes {
            let mut children = node.children;
            for child in &mut children {
                if *child < 0 {
                    let leaf = leafs
                        .get((!*child) as usize)
                        .ok_or("invalid point hull leaf")?;
                    if leaf.contents >= 0 {
                        return Err("invalid point hull contents".into());
                    }
                    *child = leaf.contents;
                } else if (*child as usize) < nodes.len() {
                    *child += base;
                } else {
                    return Err("invalid point hull child".into());
                }
            }
            clipnodes.push(ClipNode {
                plane: node.plane,
                children,
            });
        }
        for model in &mut models {
            let root = &mut model.headnodes[0];
            if *root >= 0 && !nodes.is_empty() {
                if *root as usize >= nodes.len() {
                    return Err("invalid point hull root".into());
                }
                *root += base;
            }
        }
        let entities = parse_entities(
            std::str::from_utf8(lump(LUMP_ENTITIES)).map_err(|_| "entities not UTF-8")?,
        );

        let surfaces =
            Self::build_surfaces(r, &lumps, &models, &textures, &nodes, &leafs, &planes)?;

        let (mut spawn, mut yaw) = ([0.0; 3], 0.0f32);
        let mut triggers = vec![false; models.len()];
        for ent in &entities {
            let get = |k: &str| ent.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
            if get("model").is_some() {
                if let Some(cn) = get("classname") {
                    if cn.starts_with("trigger_") {
                        if let Some(idx) = parse_model_ref(get("model")) {
                            if let Some(t) = triggers.get_mut(idx) {
                                *t = true;
                            }
                        }
                    }
                }
            }
            if get("classname") == Some("info_player_start")
                || (spawn == [0.0; 3]
                    && yaw == 0.0
                    && get("classname") == Some("info_player_deathmatch"))
            {
                if let Some(o) = get("origin").and_then(parse_vec3) {
                    spawn = o;
                }
                yaw = get("angle")
                    .and_then(|v| v.trim().parse().ok())
                    .or_else(|| get("angles").and_then(parse_vec3).map(|a| a[1]))
                    .unwrap_or(yaw);
            }
        }

        Ok(Map {
            spawn,
            yaw,
            surfaces,
            textures,
            models: models
                .into_iter()
                .zip(triggers)
                .map(|(mut m, t)| {
                    m.trigger = t;
                    m
                })
                .collect(),
            nodes,
            leafs,
            planes,
            clipnodes,
            entities,
        })
    }

    /// Leaf index at point by walking the world node tree; `None` when the map has no nodes.
    pub fn leaf_at(&self, p: [f32; 3]) -> Option<usize> {
        leaf_at_in(&self.nodes, &self.planes, p)
    }

    /// Writes all non-solid BSP leaves whose volume an AABB touches to `out`
    /// as zero-based PVS zone ids (leaf id - 1; solid leaf 0 excluded),
    /// walking the world node tree. Conservative: a box straddling a plane
    /// visits both sides. Reuses `stack` across calls; a malformed tree (out
    /// of range node/plane/leaf, or a cycle — at most `nodes.len()` node
    /// pops) is an error, never a partial result.
    pub fn leafs_touching_box(
        &self,
        mins: [f32; 3],
        maxs: [f32; 3],
        stack: &mut Vec<usize>,
        out: &mut Vec<u32>,
    ) -> Result<(), String> {
        stack.clear();
        out.clear();
        if self.nodes.is_empty() {
            return Ok(());
        }
        let result = self.collect_zones(mins, maxs, stack, out);
        if result.is_err() {
            out.clear();
        }
        result
    }

    fn collect_zones(
        &self,
        mins: [f32; 3],
        maxs: [f32; 3],
        stack: &mut Vec<usize>,
        out: &mut Vec<u32>,
    ) -> Result<(), String> {
        stack.push(0usize);
        let mut pops = 0usize;
        while let Some(idx) = stack.pop() {
            pops += 1;
            if pops > self.nodes.len() {
                return Err("malformed BSP: node tree cycle".to_string());
            }
            let node = self
                .nodes
                .get(idx)
                .ok_or_else(|| format!("malformed BSP: node {idx} out of range"))?;
            let pl = self
                .planes
                .get(node.plane)
                .ok_or_else(|| format!("malformed BSP: plane {} out of range", node.plane))?;
            // Box projection extremes onto the plane normal: corners pick
            // min or max per axis sign.
            let (mut lo, mut hi) = (0.0f32, 0.0f32);
            for a in 0..3 {
                let (lo_n, hi_n) = if pl.normal[a] < 0.0 {
                    (maxs[a], mins[a])
                } else {
                    (mins[a], maxs[a])
                };
                lo += pl.normal[a] * lo_n;
                hi += pl.normal[a] * hi_n;
            }
            let d = pl.dist;
            for (side, &child) in node.children.iter().enumerate() {
                // children[0] = front (dot >= dist): the box reaches the
                // front half-space when its max projection does.
                let reaches = if side == 0 { hi >= d } else { lo <= d };
                if !reaches {
                    continue;
                }
                if child >= 0 {
                    stack.push(child as usize);
                } else {
                    let leaf = (!child) as usize;
                    let contents = self
                        .leafs
                        .get(leaf)
                        .ok_or_else(|| format!("malformed BSP: leaf {leaf} out of range"))?
                        .contents;
                    if leaf != 0 && contents != CONTENTS_SOLID {
                        out.push((leaf - 1) as u32);
                    }
                }
            }
        }
        Ok(())
    }

    /// PVS check; conservative `true` when either row is missing.
    pub fn leaf_visible(&self, from: usize, to: usize) -> bool {
        let Some(row) = self.leafs.get(from).and_then(|l| l.vis_row.as_ref()) else {
            return true;
        };
        // Bit n-1: leaf 0 is never itself in a vis row.
        if to == 0 {
            return false;
        }
        let bit = to - 1;
        row.get(bit >> 3).is_some_and(|b| b & (1 << (bit & 7)) != 0)
    }

    /// Hull contents at a point by walking hull `hull`'s clipnode tree (root = model.headnodes[hull]).
    pub fn hull_contents(&self, model: usize, hull: usize, p: [f32; 3]) -> i32 {
        let Some(&root) = self.models.get(model).map(|m| &m.headnodes[hull.min(3)]) else {
            return CONTENTS_SOLID;
        };
        let mut idx = root;
        // Cycle guard: a tree can visit each clipnode at most once per walk.
        for _ in 0..self.clipnodes.len() + 1 {
            if idx < 0 {
                return idx;
            }
            let Some(node) = self.clipnodes.get(idx as usize) else {
                return CONTENTS_SOLID;
            };
            let Some(pl) = self.planes.get(node.plane) else {
                return CONTENTS_SOLID;
            };
            let dot = p[0] * pl.normal[0] + p[1] * pl.normal[1] + p[2] * pl.normal[2] - pl.dist;
            let child = node.children[if dot < 0.0 { 1 } else { 0 }];
            if child < 0 {
                return child;
            }
            idx = child;
        }
        CONTENTS_SOLID
    }

    fn parse_planes(r: Reader, (off, size): (usize, usize)) -> Result<Vec<Plane>, String> {
        // dplane_t: normal[3] @0, dist @12, type @16 -> 20 bytes.
        let n = size / 20;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            out.push(Plane {
                normal: r.f32x3(off + i * 20)?,
                dist: r.f32(off + i * 20 + 12)?,
            });
        }
        Ok(out)
    }

    fn parse_clipnodes(
        r: Reader,
        (off, size): (usize, usize),
        point_nodes: usize,
    ) -> Result<Vec<ClipNode>, String> {
        let n = size / 8;
        let mut out = Vec::with_capacity(n + point_nodes);
        for i in 0..n {
            let o = off + i * 8;
            out.push(ClipNode {
                plane: r.i32(o)? as usize,
                children: [r.i16(o + 4)? as i32, r.i16(o + 6)? as i32],
            });
        }
        Ok(out)
    }

    fn parse_nodes(r: Reader, (off, size): (usize, usize)) -> Result<Vec<Node>, String> {
        // dnode_t: i32 planenum @0, i16 children[2] @4, i16 mins[3] @8,
        // i16 maxs[3] @14, i16 firstface @20, i16 numfaces @22 -> 24 bytes.
        let n = size / 24;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let o = off + i * 24;
            out.push(Node {
                plane: r.i32(o)? as usize,
                children: [r.i16(o + 4)? as i32, r.i16(o + 6)? as i32],
                first_face: r.u16(o + 20)? as usize,
                num_faces: r.u16(o + 22)? as usize,
            });
        }
        Ok(out)
    }

    fn parse_leafs(
        r: Reader,
        (off, size): (usize, usize),
        vis: &[u8],
    ) -> Result<Vec<Leaf>, String> {
        let n = size / 28;
        // Leaf 0 is the shared solid leaf and never carries a vis row: the
        // rows cover leaves 1..n, so count is n - 1 (multiple-of-8 maps get
        // the exact byte count and never bleed into the next row).
        let row_bytes = if n <= 1 { 0 } else { (n - 1 + 7) / 8 };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let o = off + i * 28;
            let visofs = r.i32(o + 4)?;
            // `visofs as usize < vis.len()` guards the subtraction below against hostile lumps.
            let vis_row = if visofs >= 0 && (visofs as usize) < vis.len() {
                Some(decompress_vis(&vis[visofs as usize..], row_bytes))
            } else {
                None
            };
            out.push(Leaf {
                contents: r.i32(o)?,
                mins: [r.i16(o + 8)?, r.i16(o + 10)?, r.i16(o + 12)?],
                maxs: [r.i16(o + 14)?, r.i16(o + 16)?, r.i16(o + 18)?],
                vis_row,
            });
        }
        Ok(out)
    }

    fn parse_textures(
        r: Reader,
        (off, size): (usize, usize),
        palette: &[u8],
    ) -> Result<Vec<Texture>, String> {
        let count = r.i32(off)?;
        if count < 0 || count as usize * 4 + 4 > size {
            return Err("bad textures lump".into());
        }
        let mut out = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let base = r.i32(off + 4 + i * 4)?;
            if base < 0 {
                out.push(Texture {
                    name: String::new(),
                    width: 0,
                    height: 0,
                    rgba: Vec::new(),
                });
                continue;
            }
            // Miptex lump offsets are relative to the textures lump base.
            let b = off + base as usize;
            // dmiptex_t: name[16] @0, width @16, height @20, offsets[4] @24.
            let name = String::from_utf8_lossy(r.slice(b, 16)?)
                .trim_end_matches('\0')
                .to_string();
            let (w, h) = (r.u32(b + 16)?, r.u32(b + 20)?);
            let mip0 = r.i32(b + 24)?;
            let mut rgba = Vec::new();
            // Dimension cap keeps hostile width/height from overflowing or demanding huge mips;
            // real Quake textures are far below this.
            if mip0 >= 0 && w > 0 && h > 0 && w <= 4096 && h <= 4096 {
                // Mip offsets are relative to the miptex header itself and must stay in the lump.
                let mstart = b + mip0 as usize;
                if mstart + (w * h) as usize > off + size {
                    out.push(Texture {
                        name,
                        width: w,
                        height: h,
                        rgba: Vec::new(),
                    });
                    continue;
                }
                let is_sky = name.starts_with("sky");
                let px = r.slice(mstart, (w * h) as usize)?;
                rgba.reserve_exact((w * h * 4) as usize);
                for &idx in px {
                    let p = idx as usize * 3;
                    let a = if is_sky {
                        if idx == 0 {
                            0
                        } else {
                            255
                        }
                    } else if idx >= 224 {
                        255
                    } else {
                        0
                    };
                    rgba.extend_from_slice(&[palette[p], palette[p + 1], palette[p + 2], a]);
                }
            }
            out.push(Texture {
                name,
                width: w,
                height: h,
                rgba,
            });
        }
        Ok(out)
    }

    fn parse_models(r: Reader, (off, size): (usize, usize)) -> Result<Vec<Model>, String> {
        let n = size / 64;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let o = off + i * 64;
            let mut headnodes = [0i32; 4];
            for (j, hn) in headnodes.iter_mut().enumerate() {
                *hn = r.i32(o + 36 + j * 4)?;
            }
            out.push(Model {
                mins: r.f32x3(o)?,
                maxs: r.f32x3(o + 12)?,
                origin: r.f32x3(o + 24)?,
                headnodes,
                // dmodel_t: mins/maxs/origin (36), headnodes (16), visleafs @52,
                // firstface @56, numfaces @60.
                first_face: r.i32(o + 56)? as usize,
                num_faces: r.i32(o + 60)? as usize,
                trigger: false,
            });
        }
        Ok(out)
    }

    /// Face -> leaf map: marksurface references for leaf faces; node-split faces get the
    /// leaf found by nudging a point on the plane to the face's side. Used for the
    /// per-surface `leaf` tag (world model only, agreed with the renderer).
    fn face_leafs(
        r: Reader,
        lumps: &[(usize, usize); 15],
        nodes: &[Node],
        leafs: &[Leaf],
        planes: &[Plane],
    ) -> Result<Vec<usize>, String> {
        let (foff, fsize) = lumps[LUMP_FACES];
        let num_faces = fsize / 20;
        let (msoff, _) = lumps[LUMP_MARKSURFS];
        let mut out = vec![usize::MAX; num_faces];
        let mut refs = vec![0u32; num_faces];
        let (loff, _) = lumps[LUMP_LEAFS];
        for li in 0..leafs.len() {
            let first = r.u16(loff + li * 28 + 20)? as usize;
            let count = r.u16(loff + li * 28 + 22)? as usize;
            for k in first..first + count {
                let fi = r.u16(msoff + k * 2)? as usize;
                if fi >= num_faces {
                    return Err("marksurface out of bounds".into());
                }
                // A face marked by several leaves can't be culled against one of
                // them alone; only faces with exactly one owning leaf get a tag.
                out[fi] = if refs[fi] == 0 { li } else { usize::MAX };
                refs[fi] += 1;
            }
        }
        for n in nodes {
            for f in n.first_face..n.first_face + n.num_faces {
                if f >= num_faces {
                    return Err("node face out of bounds".into());
                }
                let fo = foff + f * 20;
                let planenum = r.u16(fo)? as usize & 0x7fff;
                let side = r.u16(fo + 2)?;
                let Some(pl) = planes.get(planenum) else {
                    return Err("face plane out of bounds".into());
                };
                let s = if side == 1 { -4.0 } else { 4.0 };
                let p = [
                    pl.normal[0] * pl.dist + pl.normal[0] * s,
                    pl.normal[1] * pl.dist + pl.normal[1] * s,
                    pl.normal[2] * pl.dist + pl.normal[2] * s,
                ];
                if refs[f] == 0 && out[f] == usize::MAX {
                    out[f] = leaf_at_in(nodes, planes, p).unwrap_or(usize::MAX);
                }
            }
        }
        Ok(out)
    }

    fn build_surfaces(
        r: Reader,
        lumps: &[(usize, usize); 15],
        models: &[Model],
        textures: &[Texture],
        nodes: &[Node],
        leafs: &[Leaf],
        planes: &[Plane],
    ) -> Result<Vec<Surface>, String> {
        let (voff, vsize) = lumps[LUMP_VERTEXES];
        let num_verts = vsize / 12;
        let (eoff, esize) = lumps[LUMP_EDGES];
        let total_edges = esize / 4;
        let (seoff, sesize) = lumps[LUMP_SURFEDGES];
        let total_surfedges = sesize / 4;
        let (tioff, tisize) = lumps[LUMP_TEXINFO];
        let num_texinfo = tisize / 40;
        let (foff, fsize) = lumps[LUMP_FACES];
        let num_faces = fsize / 20;
        let (lightoff, lightsize) = lumps[LUMP_LIGHTING];
        let face_leaf = Self::face_leafs(r, lumps, nodes, leafs, planes)?;

        let mut out = Vec::new();
        for (mi, m) in models.iter().enumerate() {
            if m.first_face + m.num_faces > num_faces {
                return Err("model face range out of bounds".into());
            }
            for f in m.first_face..m.first_face + m.num_faces {
                let fo = foff + f * 20;
                let planenum = r.u16(fo)? as usize & 0x7fff;
                let side = r.u16(fo + 2)?;
                let first_edge = r.i32(fo + 4)? as usize;
                let num_edges = r.u16(fo + 8)? as usize;
                if first_edge + num_edges > total_surfedges {
                    return Err("face surfedge range out of bounds".into());
                }
                let texinfo = r.u16(fo + 10)? as usize;
                let Some(plane) = planes.get(planenum) else {
                    return Err("face plane out of bounds".into());
                };
                if texinfo >= num_texinfo || num_edges == 0 {
                    continue;
                }
                let ti = tioff + texinfo * 40;
                let flags = r.i32(ti + 36)?;
                let miptex = r.i32(ti + 32)? as usize;
                if miptex >= textures.len() {
                    return Err("face miptex out of bounds".into());
                }
                let mut normal = plane.normal;
                if side == 1 {
                    normal = [-normal[0], -normal[1], -normal[2]];
                }
                let sv = [r.f32x3(ti)?, r.f32x3(ti + 16)?];
                let (s_shift, t_shift) = (r.f32(ti + 12)?, r.f32(ti + 28)?);
                let tex = &textures[miptex];
                let tw = if tex.width > 0 { tex.width as f32 } else { 1.0 };
                let th = if tex.height > 0 {
                    tex.height as f32
                } else {
                    1.0
                };

                let styles = {
                    let mut s = [0u8; 4];
                    s.copy_from_slice(r.slice(fo + 12, 4)?);
                    s
                };
                let lightofs = r.i32(fo + 16)?;
                let mut vertices = Vec::with_capacity(num_edges);
                let mut vertex_st = Vec::with_capacity(num_edges);
                let mut vertex_tt = Vec::with_capacity(num_edges);
                let (mut smin, mut tmin) = (f32::MAX, f32::MAX);
                let (mut smax, mut tmax) = (f32::MIN, f32::MIN);
                for k in 0..num_edges {
                    let se_abs = r.i32(seoff + (first_edge + k) * 4)?;
                    let ei = se_abs.unsigned_abs() as usize;
                    if ei >= total_edges {
                        return Err("surfedge out of bounds".into());
                    }
                    let eo = eoff + ei * 4;
                    let v = if se_abs < 0 {
                        r.u16(eo + 2)?
                    } else {
                        r.u16(eo)?
                    } as usize;
                    if v >= num_verts {
                        return Err("edge vertex out of bounds".into());
                    }
                    let p = r.f32x3(voff + v * 12)?;
                    let s_raw = p[0] * sv[0][0] + p[1] * sv[0][1] + p[2] * sv[0][2] + s_shift;
                    let t_raw = p[0] * sv[1][0] + p[1] * sv[1][1] + p[2] * sv[1][2] + t_shift;
                    smin = smin.min(s_raw);
                    tmin = tmin.min(t_raw);
                    smax = smax.max(s_raw);
                    tmax = tmax.max(t_raw);
                    let uv = [s_raw / tw, t_raw / th];
                    vertices.push(Vertex {
                        position: p,
                        normal,
                        uv,
                        light_uv: [0.0, 0.0],
                    });
                    vertex_st.push(s_raw);
                    vertex_tt.push(t_raw);
                }
                // Lightmap: snap sample bounds to 16-unit cells (floor min / ceil max);
                // special-flag faces, missing data (-1), or no styles get no light.
                let light = if flags & 1 == 0 && lightofs >= 0 && styles[0] != 255 {
                    let smin = (smin / 16.0).floor() * 16.0;
                    let tmin = (tmin / 16.0).floor() * 16.0;
                    let smax = (smax / 16.0).ceil() * 16.0;
                    let tmax = (tmax / 16.0).ceil() * 16.0;
                    let (lw, lh) = (
                        ((smax - smin) / 16.0) as usize + 1,
                        ((tmax - tmin) / 16.0) as usize + 1,
                    );
                    let nstyles = styles.iter().position(|&s| s == 255).unwrap_or(4);
                    let bytes = nstyles * lw * lh;
                    let start = lightofs as usize;
                    if start + bytes > lightsize {
                        return Err("face light data out of bounds".into());
                    }
                    let samples = r.slice(lightoff + start, bytes)?.to_vec();
                    for (v, s_raw) in vertices.iter_mut().zip(vertex_st.iter()) {
                        v.light_uv = [(s_raw - smin) / 16.0, v.light_uv[1]];
                    }
                    for (v, t_raw) in vertices.iter_mut().zip(vertex_tt.iter()) {
                        v.light_uv = [v.light_uv[0], (t_raw - tmin) / 16.0];
                    }
                    Some(FaceLight {
                        width: lw,
                        height: lh,
                        styles,
                        samples,
                    })
                } else {
                    None
                };
                // Fan around vertex 0; orient each triangle CCW w.r.t. the face normal
                // independently (collinear leading verts would flip the whole fan if
                // judged from the first triangle alone). Zero-area triangles are skipped.
                let cross = |a: usize, b: usize| {
                    let (va, vb) = (&vertices[a], &vertices[b]);
                    [
                        (va.position[1] - vertices[0].position[1])
                            * (vb.position[2] - vertices[0].position[2])
                            - (va.position[2] - vertices[0].position[2])
                                * (vb.position[1] - vertices[0].position[1]),
                        (va.position[2] - vertices[0].position[2])
                            * (vb.position[0] - vertices[0].position[0])
                            - (va.position[0] - vertices[0].position[0])
                                * (vb.position[2] - vertices[0].position[2]),
                        (va.position[0] - vertices[0].position[0])
                            * (vb.position[1] - vertices[0].position[1])
                            - (va.position[1] - vertices[0].position[1])
                                * (vb.position[0] - vertices[0].position[0]),
                    ]
                };
                let mut indices = Vec::with_capacity((num_edges - 2).max(0) * 3);
                for k in 2..num_edges {
                    let c = cross(k - 1, k);
                    let dot = c[0] * normal[0] + c[1] * normal[1] + c[2] * normal[2];
                    if dot > 0.0 {
                        indices.extend_from_slice(&[k as u32 - 1, k as u32, 0]);
                    } else if dot < 0.0 {
                        indices.extend_from_slice(&[k as u32, k as u32 - 1, 0]);
                    }
                }
                out.push(Surface {
                    texture: miptex,
                    vertices,
                    indices,
                    model: mi,
                    leaf: face_leaf[f],
                    light,
                });
            }
        }
        Ok(out)
    }
}

/// Leaf index at a point walking the node tree; shared by `Map::leaf_at` and face tagging.
fn leaf_at_in(nodes: &[Node], planes: &[Plane], p: [f32; 3]) -> Option<usize> {
    let mut idx = 0usize;
    // Cycle guard: a tree can visit each node at most once per walk.
    for _ in 0..nodes.len() + 1 {
        let node = nodes.get(idx)?;
        let pl = planes.get(node.plane)?;
        let dot = p[0] * pl.normal[0] + p[1] * pl.normal[1] + p[2] * pl.normal[2] - pl.dist;
        let child = node.children[if dot < 0.0 { 1 } else { 0 }];
        if child < 0 {
            return Some((!child) as usize);
        }
        idx = child as usize;
    }
    None
}

fn parse_model_ref(model: Option<&str>) -> Option<usize> {
    let m = model?;
    m.strip_prefix('*')?.parse().ok()
}

fn parse_vec3(s: &str) -> Option<[f32; 3]> {
    let mut it = s.split_whitespace();
    Some([
        it.next()?.parse().ok()?,
        it.next()?.parse().ok()?,
        it.next()?.parse().ok()?,
    ])
}

fn decompress_vis(src: &[u8], size: usize) -> Vec<u8> {
    let mut out = vec![0u8; size];
    let (mut o, mut i) = (0usize, 0usize);
    while o < size && i < src.len() {
        let b = src[i];
        i += 1;
        if b == 0 {
            // BSP29: 0,count = count zero bytes; nonzero = literal byte.
            let Some(n) = src.get(i) else { break };
            i += 1;
            o += *n as usize;
        } else {
            out[o] = b;
            o += 1;
        }
    }
    out
}

/// Minimal Quake entity lump parser: `{ "key" "value" ... }` blocks.
fn parse_entities(s: &str) -> Vec<Vec<(String, String)>> {
    let mut out = Vec::new();
    let mut cur: Vec<(String, String)> = Vec::new();
    let mut expect_value = false;
    let mut chars = s.chars().peekable();
    while let Some(&c) = chars.peek() {
        if c == '{' {
            cur.clear();
            expect_value = false;
            chars.next();
        } else if c == '}' {
            chars.next();
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else if c == '"' {
            chars.next();
            let mut val = String::new();
            while let Some(&q) = chars.peek() {
                chars.next();
                match q {
                    '"' => break,
                    '\\' => {
                        if let Some(&e) = chars.peek() {
                            chars.next();
                            val.push(e);
                        }
                    }
                    _ => val.push(q),
                }
            }
            if expect_value {
                cur.last_mut().unwrap().1 = val;
            } else {
                cur.push((val, String::new()));
            }
            expect_value = !expect_value;
        } else {
            chars.next();
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid BSP29 blob in memory.
    struct BspBuilder {
        planes: Vec<Plane>,
        verts: Vec<[f32; 3]>,
        edges: Vec<(u16, u16)>,
        surfedges: Vec<i32>,
        texinfo: Vec<([f32; 4], [f32; 4], i32, i32)>,
        faces: Vec<(u16, u16, i32, u16, u16)>, // planenum, side, firstedge, numedges, texinfo
        nodes: Vec<Node>,
        leafs: Vec<(i32, i32, u16, u16)>, // contents, visofs, firstmark, nummark
        marks: Vec<u16>,
        vis: Vec<u8>,
        clipnodes: Vec<ClipNode>,
        models: Vec<Model>,
        entities: String,
        tex_name: String,
        /// Per-face (styles, lightofs); defaults to no light data ([255;4], -1).
        face_light: Vec<([u8; 4], i32)>,
        lighting: Vec<u8>,
    }

    impl BspBuilder {
        fn new() -> Self {
            Self {
                planes: vec![Plane { normal: [0.0, 0.0, 1.0], dist: 24.0 }],
                verts: vec![[0.0, 0.0, 24.0], [64.0, 0.0, 24.0], [64.0, 64.0, 24.0], [0.0, 64.0, 24.0]],
                edges: vec![(0, 1), (1, 2), (2, 3), (3, 0)],
                surfedges: vec![0, 1, 2, 3],
                texinfo: vec![([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], 0, 0)],
                faces: vec![(0, 0, 0, 4, 0)],
                nodes: Vec::new(),
                leafs: vec![(CONTENTS_SOLID, -1, 0, 0), (CONTENTS_EMPTY, 0, 0, 1)],
                marks: vec![0],
                vis: vec![0b11],
                clipnodes: vec![ClipNode { plane: 0, children: [CONTENTS_SOLID, CONTENTS_SOLID] }],
                models: vec![Model {
                    mins: [0.0; 3],
                    maxs: [64.0, 64.0, 24.0],
                    origin: [0.0; 3],
                    headnodes: [0, 0, 0, 0],
                    first_face: 0,
                    num_faces: 1,
                    trigger: false,
                }],
                entities: "{\n\"classname\" \"worldspawn\"\n\"origin\" \"0 0 0\"\n}\n{\n\"classname\" \"info_player_start\"\n\"origin\" \"32 64 24\"\n\"angle\" \"90\"\n}\n{\n\"classname\" \"trigger_once\"\n\"model\" \"*1\"\n}\n".into(),
                tex_name: "test".into(),
                face_light: Vec::new(),
                lighting: Vec::new(),
            }
        }

        fn build(&self) -> Vec<u8> {
            let mut textures = Vec::new();
            // 1 texture: 4x4 miptex, mip0 all palette idx 0..16.
            let mut tex = Vec::new();
            let mut name = [0u8; 16];
            name[..self.tex_name.len()].copy_from_slice(self.tex_name.as_bytes());
            tex.extend_from_slice(&name);
            tex.extend_from_slice(&4u32.to_le_bytes()); // width @16
            tex.extend_from_slice(&4u32.to_le_bytes()); // height @20
            tex.extend_from_slice(&40i32.to_le_bytes()); // mip0 @24, relative to header
            tex.extend_from_slice(&[0u8; 12]); // unused mip offsets 1..3
            for i in 0..16u8 {
                tex.push(i);
            }
            textures.extend_from_slice(&1u32.to_le_bytes());
            textures.extend_from_slice(&8u32.to_le_bytes()); // offset to miptex 0, relative to lump base
            textures.extend_from_slice(&tex);

            let put = |v: &mut Vec<u8>, b: &[u8]| v.extend_from_slice(b);
            let mut planes = Vec::new();
            for p in &self.planes {
                put(
                    &mut planes,
                    &p.normal.map(|f| f.to_bits()).map(u32::to_le_bytes).concat(),
                );
                put(&mut planes, &p.dist.to_le_bytes());
                put(&mut planes, &0i32.to_le_bytes()); // type
            }
            let mut verts = Vec::new();
            for v in &self.verts {
                put(
                    &mut verts,
                    &v.map(|f| f.to_bits()).map(u32::to_le_bytes).concat(),
                );
            }
            let mut edges = Vec::new();
            for (a, b) in &self.edges {
                put(&mut edges, &a.to_le_bytes());
                put(&mut edges, &b.to_le_bytes());
            }
            let mut surfedges = Vec::new();
            for e in &self.surfedges {
                put(&mut surfedges, &e.to_le_bytes());
            }
            let mut texinfo = Vec::new();
            for (s, t, mi, fl) in &self.texinfo {
                put(
                    &mut texinfo,
                    &s.map(|f| f.to_bits()).map(u32::to_le_bytes).concat(),
                );
                put(
                    &mut texinfo,
                    &t.map(|f| f.to_bits()).map(u32::to_le_bytes).concat(),
                );
                put(&mut texinfo, &(*mi as u32).to_le_bytes());
                put(&mut texinfo, &(*fl as u32).to_le_bytes());
            }
            let mut faces = Vec::new();
            for (fi, (p, s, fe, ne, ti)) in self.faces.iter().enumerate() {
                let (st, lo) = self
                    .face_light
                    .get(fi)
                    .copied()
                    .unwrap_or(([255u8; 4], -1i32));
                put(&mut faces, &p.to_le_bytes());
                put(&mut faces, &s.to_le_bytes());
                put(&mut faces, &(*fe as u32).to_le_bytes());
                put(&mut faces, &ne.to_le_bytes());
                put(&mut faces, &ti.to_le_bytes());
                put(&mut faces, &st); // styles
                put(&mut faces, &lo.to_le_bytes()); // lightofs
            }
            let mut nodes = Vec::new();
            for n in &self.nodes {
                put(&mut nodes, &(n.plane as u32).to_le_bytes());
                put(
                    &mut nodes,
                    &n.children.map(|c| c as i16).map(i16::to_le_bytes).concat(),
                );
                put(&mut nodes, &[0u8; 12]); // mins/maxs before face refs
                put(&mut nodes, &(n.first_face as u16).to_le_bytes());
                put(&mut nodes, &(n.num_faces as u16).to_le_bytes());
            }
            let mut leafs = Vec::new();
            for (contents, visofs, fm, nm) in &self.leafs {
                put(&mut leafs, &(*contents as u32).to_le_bytes());
                put(&mut leafs, &(*visofs as u32).to_le_bytes());
                put(&mut leafs, &[0u8; 12]); // mins/maxs
                put(&mut leafs, &fm.to_le_bytes());
                put(&mut leafs, &nm.to_le_bytes());
                put(&mut leafs, &[0u8; 4]); // ambient
            }
            let mut marks = Vec::new();
            for m in &self.marks {
                put(&mut marks, &m.to_le_bytes());
            }
            let mut clipnodes = Vec::new();
            for c in &self.clipnodes {
                put(&mut clipnodes, &(c.plane as u32).to_le_bytes());
                put(
                    &mut clipnodes,
                    &c.children.map(|x| x as i16).map(i16::to_le_bytes).concat(),
                );
            }
            let mut models = Vec::new();
            for m in &self.models {
                put(
                    &mut models,
                    &m.mins.map(|f| f.to_bits()).map(u32::to_le_bytes).concat(),
                );
                put(
                    &mut models,
                    &m.maxs.map(|f| f.to_bits()).map(u32::to_le_bytes).concat(),
                );
                put(
                    &mut models,
                    &m.origin.map(|f| f.to_bits()).map(u32::to_le_bytes).concat(),
                );
                for hn in m.headnodes {
                    put(&mut models, &hn.to_le_bytes());
                }
                put(&mut models, &1i32.to_le_bytes()); // visleafs
                put(&mut models, &(m.first_face as u32).to_le_bytes());
                put(&mut models, &(m.num_faces as u32).to_le_bytes());
            }
            let ents = self.entities.as_bytes();

            let lumps: [&[u8]; 15] = [
                ents,
                &planes,
                &textures,
                &verts,
                &self.vis,
                &nodes,
                &texinfo,
                &faces,
                &self.lighting,
                &clipnodes,
                &leafs,
                &marks,
                &edges,
                &surfedges,
                &models,
            ];
            let mut out = Vec::new();
            put(&mut out, &29u32.to_le_bytes());
            let mut offset = 4 + 15 * 8;
            let mut table = Vec::new();
            for l in lumps {
                put(&mut table, &(offset as u32).to_le_bytes());
                put(&mut table, &(l.len() as u32).to_le_bytes());
                offset += l.len();
            }
            out.extend_from_slice(&table);
            for l in lumps {
                out.extend_from_slice(l);
            }
            out
        }
    }

    const PALETTE: [u8; 768] = [0; 768];

    #[test]
    fn parse_minimal_map() {
        let map = Map::parse(&BspBuilder::new().build(), &PALETTE).expect("parse");
        assert_eq!(map.spawn, [32.0, 64.0, 24.0]);
        assert!((map.yaw - 90.0).abs() < 1e-4);
        assert_eq!(map.models.len(), 1);
        assert_eq!(map.surfaces.len(), 1);
        assert_eq!(map.surfaces[0].texture, 0);
        assert_eq!(map.surfaces[0].model, 0);
        assert_eq!(map.surfaces[0].leaf, 1); // leaf 1 marks face 0
        assert_eq!(map.surfaces[0].vertices.len(), 4);
        // Quad verts are CCW in XY seen from +Z (= face normal); each fan triangle
        // is emitted CCW: [1,2,0] and [2,3,0].
        assert_eq!(map.surfaces[0].indices, [1, 2, 0, 2, 3, 0]);
        assert_eq!(map.textures[0].name, "test");
        assert_eq!(map.textures[0].rgba.len(), 4 * 4 * 4);
        // The trigger entity references model 1, which doesn't exist; model 0 is not a trigger.
        assert!(!map.models[0].trigger);
        // Fixtures write lightofs -1 / styles 255: no light data anywhere.
        assert!(map.surfaces[0].light.is_none());
        assert_eq!(map.surfaces[0].vertices[0].light_uv, [0.0, 0.0]);
        // Palette indices 0..16 are < 224 -> alpha 0.
        assert!(map.textures[0].rgba.chunks_exact(4).all(|px| px[3] == 0));
    }

    #[test]
    fn lightmap_extents_include_shift() {
        // Fractional shifts s=8, t=-8: shifted ranges are s [8,72], t [-8,56];
        // floors snap to s 0..80, t -16..64 -> 6x6 grid. light_uv is
        // (shifted/16 - floor(min)/16), so whole-cell shifts cancel.
        let mut b = BspBuilder::new();
        b.texinfo = vec![([1.0, 0.0, 0.0, 8.0], [0.0, 1.0, 0.0, -8.0], 0, 0)];
        b.lighting = vec![0u8; 36];
        b.face_light = vec![([0, 255, 255, 255], 0)];
        let map = Map::parse(&b.build(), &PALETTE).unwrap();
        let l = map.surfaces[0].light.as_ref().expect("light parsed");
        assert_eq!((l.width, l.height), (6, 6));
        assert_eq!(map.surfaces[0].vertices[0].light_uv, [0.5, 0.5]);
        assert_eq!(map.surfaces[0].vertices[2].light_uv, [4.5, 4.5]);
    }

    #[test]
    fn lightmap_extents_and_styles() {
        let mut b = BspBuilder::new();
        // 64x64 quad, texinfo vecs identity/shift 0: bounds [0,64] snap to
        // exactly one 16-cell, so 5x5 samples. Two style planes.
        let samples: Vec<u8> = (0..25).chain((0..25).map(|i| i * 2)).collect();
        b.lighting = samples;
        b.face_light = vec![([0, 1, 255, 255], 0)];
        let map = Map::parse(&b.build(), &PALETTE).unwrap();
        let l = map.surfaces[0].light.as_ref().expect("light parsed");
        assert_eq!((l.width, l.height), (5, 5));
        assert_eq!(l.styles, [0, 1, 255, 255]);
        assert_eq!(l.samples.len(), 2 * 25);
        assert_eq!(l.samples[24], 24);
        assert_eq!(l.samples[49], 48);
        // Local sample coords, no half-pixel: corners map to 0 and width-1.
        assert_eq!(map.surfaces[0].vertices[0].light_uv, [0.0, 0.0]);
        assert_eq!(map.surfaces[0].vertices[2].light_uv, [4.0, 4.0]);
    }

    #[test]
    fn lightmap_rejects_out_of_bounds() {
        let mut b = BspBuilder::new();
        b.lighting = vec![0u8; 10]; // needs 25 bytes for one plane
        b.face_light = vec![([0, 255, 255, 255], 0)];
        assert!(Map::parse(&b.build(), &PALETTE).is_err());
    }

    #[test]
    fn texture_alpha_rules() {
        // Palette with a fullbright color and a sky texture exercising index-0 rule.
        let mut pal = [0u8; 768];
        pal[224 * 3..224 * 3 + 3].copy_from_slice(&[9, 9, 9]);
        let mut b = BspBuilder::new();
        b.tex_name = "sky1".into();
        let map = Map::parse(&b.build(), &pal).unwrap();
        // Indices 0..16: sky alpha is 0 only for index 0, 255 otherwise.
        assert_eq!(map.textures[0].rgba[0..4], [0, 0, 0, 0]);
        assert_eq!(map.textures[0].rgba[4..8], [0, 0, 0, 255]);
        // Non-sky with index 224 would be 255; check via a same-sized alpha probe:
        // rebuild with a normal name and the fullbright palette entry unreachable by
        // indices 0..16, so still 0 — the >=224 branch is covered by real maps.
        let b2 = BspBuilder::new();
        let map2 = Map::parse(&b2.build(), &pal).unwrap();
        assert!(map2.textures[0].rgba.chunks_exact(4).all(|px| px[3] == 0));
    }

    #[test]
    fn pvs_and_hull() {
        let map = Map::parse(&BspBuilder::new().build(), &PALETTE).unwrap();
        // Leaf 0 has no vis data -> conservative true.
        assert!(map.leaf_visible(0, 1));
        // Leaf 1 sees leafs 1 and 2 (row 0b11, bit n-1); leaf 0 is never in a row.
        assert!(!map.leaf_visible(1, 0));
        assert!(map.leaf_visible(1, 1));
        assert!(map.leaf_visible(1, 2));
        assert!(!map.leaf_visible(1, 3));
        // hull_contents walks clipnodes: both children solid.
        assert_eq!(map.hull_contents(0, 0, [32.0, 32.0, 4.0]), CONTENTS_SOLID);
        assert_eq!(map.leaf_at([1.0, 2.0, 3.0]), None); // no nodes
    }

    #[test]
    fn rejects_truncated_and_bad_version() {
        let mut good = BspBuilder::new().build();
        good.truncate(good.len() / 2);
        assert!(Map::parse(&good, &PALETTE).is_err());
        let mut bad = BspBuilder::new().build();
        bad[0..4].copy_from_slice(&42u32.to_le_bytes());
        assert!(Map::parse(&bad, &PALETTE).is_err());
        assert!(Map::parse(&BspBuilder::new().build(), &[0u8; 100]).is_err());
    }

    #[test]
    fn edge_probe_uses_render_leaves_not_the_player_hull() {
        let mut b = BspBuilder::new();
        b.nodes.push(Node {
            plane: 0,
            children: [-2, -1],
            first_face: 0,
            num_faces: 1,
        });
        let map = Map::parse(&b.build(), &PALETTE).unwrap();
        let above = [32., 32., 24.03125];
        assert_eq!(map.hull_contents(0, 0, above), CONTENTS_EMPTY);
        assert_eq!(map.hull_contents(0, 1, above), CONTENTS_SOLID);
        let start = glam::Vec3::from(above);
        let zero = glam::Vec3::ZERO;
        let trace =
            crate::physics::move_world(&map, start, zero, zero, start - glam::Vec3::Z * 34.);
        assert!(!trace.startsolid && trace.fraction < 1.0);
    }

    #[test]
    fn vis_decompression_literals_and_zeros() {
        // Nonzero bytes are literals; 0,count is a zero run of `count`.
        let src = [0xAA, 0, 2, 0xBB, 0xCC, 0xDD];
        let out = decompress_vis(&src, 6);
        assert_eq!(out, [0xAA, 0, 0, 0xBB, 0xCC, 0xDD]);
    }

    #[test]
    fn pvs_rows_count_leafs_minus_solid() {
        // 17 leafs = solid leaf 0 + 16 rows: row_bytes must be exactly 2
        // (ceil((n-1)/8)); the old ceil(n/8) would give 3 and bleed the next
        // row into every decompressed row on multiple-of-8 maps.
        let mut b = BspBuilder::new();
        b.leafs = (0..17)
            .map(|i| {
                if i == 0 {
                    (CONTENTS_SOLID, -1, 0, 0)
                } else {
                    (CONTENTS_EMPTY, (i - 1) * 3, 0, 0)
                }
            })
            .collect();
        b.marks = Vec::new();
        // Row for leaf k (1..=16) sets exactly bit k-1, byte (k-1)/8.
        b.vis = (1..=16u32)
            .flat_map(|k| {
                // The zero byte is a one-byte run in BSP visibility data.
                let bit = 1u8 << ((k - 1) % 8);
                if k <= 8 {
                    [bit, 0, 1]
                } else {
                    [0, 1, bit]
                }
            })
            .collect();
        let map = Map::parse(&b.build(), &PALETTE).unwrap();
        assert_eq!(map.leafs.len(), 17);
        for (k, leaf) in map.leafs[1..].iter().enumerate() {
            let row = leaf.vis_row.as_ref().expect("row");
            assert_eq!(row.len(), 2, "leaf {}: exact row bytes", k + 1);
            assert!(map.leaf_visible(k + 1, k + 1), "leaf {} sees itself", k + 1);
            if k + 1 > 1 {
                assert!(!map.leaf_visible(k + 1, 1), "leaf {} bit 0 clear", k + 1);
            }
            // Padding bit 16 (byte 2) is never referenced.
            assert!(!map.leaf_visible(k + 1, 17));
        }
        assert!(!map.leaf_visible(16, 1), "leaf 16's row is [0, 0x80]");
        assert!(map.leaf_visible(16, 16));
    }

    #[test]
    fn leafs_touching_box_walks_world_tree() {
        let mut b = BspBuilder::new();
        // Plane 0 (z=24) splits: front -> leaf 1 (empty), back -> leaf 2 (solid).
        b.nodes = vec![Node {
            plane: 0,
            children: [-2, -3], // !1, !2
            first_face: 0,
            num_faces: 0,
        }];
        b.leafs = vec![
            (CONTENTS_SOLID, -1, 0, 0),
            (CONTENTS_EMPTY, -1, 0, 0),
            (CONTENTS_SKY, -1, 0, 0),
        ];
        let map = Map::parse(&b.build(), &PALETTE).unwrap();
        let mut stack = Vec::new();
        let mut zones = Vec::new();
        let mut probe = |map: &Map, mins, maxs, stack: &mut Vec<usize>, zones: &mut Vec<u32>| {
            map.leafs_touching_box(mins, maxs, stack, zones).unwrap();
            zones.clone()
        };
        // Fully above the plane: only the front leaf, zero-based zone id.
        assert_eq!(
            probe(
                &map,
                [0.0, 0.0, 26.0],
                [64.0, 64.0, 48.0],
                &mut stack,
                &mut zones
            ),
            [0]
        );
        // Straddling: conservative both-sides visit, solid leaf 0 excluded.
        assert_eq!(
            probe(
                &map,
                [0.0, 0.0, 0.0],
                [64.0, 64.0, 48.0],
                &mut stack,
                &mut zones
            ),
            [0, 1]
        );
        // Boundary-touching box (max == plane dist) conservatively includes the front leaf.
        assert_eq!(
            probe(
                &map,
                [0.0, 0.0, 0.0],
                [64.0, 64.0, 24.0],
                &mut stack,
                &mut zones
            ),
            [0, 1]
        );
        // Fully below: only the back leaf.
        assert_eq!(
            probe(
                &map,
                [0.0, 0.0, 0.0],
                [64.0, 64.0, 10.0],
                &mut stack,
                &mut zones
            ),
            [1]
        );
    }

    #[test]
    fn leafs_touching_box_rejects_cycles() {
        let mut b = BspBuilder::new();
        // Node 0 front -> node 1, node 1 front -> node 0: a cycle.
        b.nodes = vec![
            Node {
                plane: 0,
                children: [1, -3],
                first_face: 0,
                num_faces: 0,
            },
            Node {
                plane: 0,
                children: [0, -2],
                first_face: 0,
                num_faces: 0,
            },
        ];
        b.leafs = vec![
            (CONTENTS_SOLID, -1, 0, 0),
            (CONTENTS_EMPTY, -1, 0, 0),
            (CONTENTS_EMPTY, -1, 0, 0),
        ];
        let map = Map::parse(&b.build(), &PALETTE).unwrap();
        let mut stack = Vec::new();
        let mut zones = Vec::new();
        assert!(map
            .leafs_touching_box([0.0, 0.0, 0.0], [64.0, 64.0, 48.0], &mut stack, &mut zones)
            .is_err());
        // Error, not partial: nothing was appended.
        assert!(zones.is_empty());
    }

    #[test]
    fn winding_flipped_when_cw() {
        // Reorder surfedges so the quad winds CW seen from the face normal; parse must flip back.
        let mut b = BspBuilder::new();
        // Reversed edge refs give vertex order [0,3,2,1] = CW around +Z normal.
        b.surfedges = vec![-3, -2, -1, 1];
        let map = Map::parse(&b.build(), &PALETTE).unwrap();
        assert_eq!(map.surfaces[0].indices, [2, 1, 0, 3, 2, 0]);
    }

    #[test]
    fn collinear_first_three_verts() {
        // First three verts are collinear: that fan triangle has zero area and is
        // skipped; the rest are still oriented against the face normal.
        let mut b = BspBuilder::new();
        b.verts = vec![
            [0.0, 0.0, 24.0],
            [32.0, 32.0, 24.0],
            [64.0, 64.0, 24.0],
            [64.0, 0.0, 24.0],
        ];
        b.surfedges = vec![0, 1, 2, 3];
        let map = Map::parse(&b.build(), &PALETTE).unwrap();
        assert_eq!(map.surfaces[0].indices, [3, 2, 0]);
    }

    #[test]
    fn entity_parser_key_values() {
        let ents = parse_entities("{ \"classname\" \"worldspawn\" \"message\" \"a \\\"q\\\" b\" }\n{ \"classname\" \"trigger_once\" \"model\" \"*1\" }");
        assert_eq!(ents.len(), 2);
        assert_eq!(
            ents[0].iter().find(|(k, _)| k == "classname").unwrap().1,
            "worldspawn"
        );
        assert_eq!(
            ents[0].iter().find(|(k, _)| k == "message").unwrap().1,
            "a \"q\" b"
        );
        assert_eq!(ents[1].iter().find(|(k, _)| k == "model").unwrap().1, "*1");
    }

    /// Opt-in integration test over real shareware maps. Set QUAKE_ID1 to the id1 dir.
    #[test]
    fn real_maps() {
        let Ok(dir) = std::env::var("QUAKE_ID1") else {
            return;
        };
        let vfs = crate::vfs::Vfs::open(std::path::Path::new(&dir)).expect("vfs open");
        let palette = vfs.read("gfx/palette.lmp").expect("palette.lmp");
        let names = [
            "start", "e1m1", "e1m2", "e1m3", "e1m4", "e1m5", "e1m6", "e1m7", "e1m8",
        ];
        for name in names {
            let bytes = vfs
                .read(&format!("maps/{name}.bsp"))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let map = Map::parse(&bytes, &palette).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(!map.surfaces.is_empty(), "{name} has no surfaces");
            assert!(!map.models.is_empty(), "{name} has no models");
            assert!(
                map.leafs.iter().any(|l| l.vis_row.is_some()),
                "{name} has no vis"
            );
            assert!(
                map.surfaces
                    .iter()
                    .any(|s| s.model == 0 && s.leaf != usize::MAX),
                "{name} has no leaf-tagged world faces"
            );
            assert!(
                !map.models.iter().all(|m| m.trigger),
                "{name} marked everything trigger"
            );
            // Real light data: some faces have lightmaps with valid plane counts,
            // and special/missing-data faces are correctly skipped.
            let lit: Vec<&FaceLight> = map
                .surfaces
                .iter()
                .filter_map(|s| s.light.as_ref())
                .collect();
            assert!(!lit.is_empty(), "{name} has no lit surfaces");
            assert!(
                lit.len() < map.surfaces.len(),
                "{name} lit every surface (special faces not skipped)"
            );
            for l in &lit {
                assert!(l.styles[0] != 255);
                assert_eq!(l.samples.len() % (l.width * l.height), 0);
                let nstyles = l.styles.iter().position(|&s| s == 255).unwrap_or(4);
                assert_eq!(l.samples.len(), nstyles * l.width * l.height);
            }
            // Alpha rule: only 0 or 255, and fullbright indices exist in real maps.
            let mut opaque = 0;
            for t in &map.textures {
                for px in t.rgba.chunks_exact(4) {
                    assert!(px[3] == 0 || px[3] == 255);
                    opaque += (px[3] == 255) as usize;
                }
            }
            assert!(opaque > 0, "{name} has no opaque texels");
        }
    }
}
