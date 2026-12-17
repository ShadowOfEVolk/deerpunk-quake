//! WAD2 + palette + Quake pic decoder and the RGBA HUD atlas.
//!
//! Everything here is pure byte→RGBA decoding over a `&Vfs`; no engine state.
//! `GfxAssets::load` reads `gfx.wad` + `gfx/palette.lmp` and packs CONCHARS
//! (8x8 console font) and the big NUM digits (24x24, 0..9 plus minus) into a
//! fixed 256x256 RGBA atlas. `Rect`s record each glyph's atlas placement so
//! `hud` can emit uv rects.

use quake_common::Vfs;

/// Atlas pixel size (CONCHARS + digits fit in the top-left grid).
pub const ATLAS_SIZE: usize = 256;
/// Cell pitch of the atlas grid (largest pic is 24x24).
const CELL: usize = 32;
/// Palette-index transparency byte.
const TRANSPARENT: u8 = 255;

/// Atlas placement of one pic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// Decoded WAD2 pic (palette-index bytes, 255 = transparent).
struct Pic {
    w: usize,
    h: usize,
    data: Vec<u8>,
}

/// Everything the HUD draws with: the atlas RGBA + per-glyph placements.
pub struct GfxAssets {
    /// 256x256x4 RGBA8 atlas pixels.
    pub rgba: Vec<u8>,
    /// NUM_0..NUM_9, index 10 = NUM_MINUS.
    pub digits: [Rect; 11],
    /// BACKTILE (64x64 menu background), when present.
    pub tile: Option<Rect>,
}

impl GfxAssets {
    /// Load + pack the atlas from `gfx.wad` and `gfx/palette.lmp`.
    pub fn load(vfs: &Vfs) -> Result<Self, String> {
        Self::load_from(&vfs.read("gfx.wad")?, &vfs.read("gfx/palette.lmp")?)
    }

    /// Pack the atlas from raw `gfx.wad` + palette bytes (pure, testable).
    fn load_from(wad_bytes: &[u8], pal_bytes: &[u8]) -> Result<Self, String> {
        let wad = Wad::parse(wad_bytes)?;
        let pal = palette(pal_bytes)?;

        let mut chars = wad.lump("conchars").ok_or("gfx.wad: no conchars")?;
        if chars.len() != 128 * 128 {
            return Err("invalid conchars size".into());
        }
        for pixel in &mut chars {
            if *pixel == 0 {
                *pixel = TRANSPARENT;
            }
        }
        let chars = Pic {
            w: 128,
            h: 128,
            data: chars,
        };

        let names = [
            "num_0",
            "num_1",
            "num_2",
            "num_3",
            "num_4",
            "num_5",
            "num_6",
            "num_7",
            "num_8",
            "num_9",
            "num_minus",
        ];
        let mut pics = vec![chars];
        for name in &names {
            let raw = wad
                .lump(name)
                .ok_or_else(|| format!("gfx.wad: no {name}"))?;
            pics.push(decode_pic(&raw)?);
        }

        let tile = wad
            .lump("backtile")
            .map(|raw| decode_pic(&raw))
            .transpose()?;

        // Fixed grid: row 0..3 = CONCHARS (128x128 spans 4 cell-rows,
        // col 0..3); digits below in one 24px band; tile after that.
        let mut digits: [Option<Rect>; 11] = [None; 11];
        let mut rgba = vec![0u8; ATLAS_SIZE * ATLAS_SIZE * 4];
        let mut place = |pic: &Pic, x: usize, y: usize| -> Rect {
            blit(&mut rgba, ATLAS_SIZE, x, y, pic, &pal);
            Rect {
                x,
                y,
                w: pic.w,
                h: pic.h,
            }
        };
        place(&pics[0], 0, 0);
        for i in 0..11 {
            let r = digit_rect(i);
            place(&pics[1 + i], r.x, r.y);
            digits[i] = Some(r);
        }
        let tile = match &tile {
            Some(pic) => Some(place(pic, 0, 192)),
            None => None,
        };

        Ok(GfxAssets {
            rgba,
            digits: digits.map(|r| r.expect("all 11 digit pics placed")),
            tile,
        })
    }
}

/// Console-font glyph `c` (0x20..=0x7F) in the atlas: 8x8 cell of CONCHARS.
pub fn glyph(c: u8) -> Rect {
    let idx = c as usize;
    Rect {
        x: (idx % 16) * 8,
        y: (idx / 16) * 8,
        w: 8,
        h: 8,
    }
}

/// Atlas origin of digit `i` (0..=10; 10 = NUM_MINUS).
fn digit_rect(i: usize) -> Rect {
    Rect {
        x: (i % 8) * CELL,
        y: 128 + (i / 8) * CELL,
        w: 24,
        h: 24,
    }
}

/// WAD2 directory + lump access.
struct Wad {
    data: Vec<u8>,
    lumps: Vec<(String, u32, u32)>, // (name, filepos, size)
}

impl Wad {
    fn parse(data: &[u8]) -> Result<Self, String> {
        if data.len() < 12 || &data[0..4] != b"WAD2" {
            return Err("gfx.wad: not a WAD2 file".into());
        }
        let num = i32::from_le_bytes(data[4..8].try_into().unwrap());
        let table = i32::from_le_bytes(data[8..12].try_into().unwrap());
        if num < 0 || table < 0 {
            return Err("gfx.wad: bad header".into());
        }
        let (num, table) = (num as usize, table as usize);
        if table + num * 32 > data.len() {
            return Err("gfx.wad: directory out of range".into());
        }
        let mut lumps = Vec::with_capacity(num);
        for e in data[table..table + num * 32].chunks_exact(32) {
            let filepos = i32::from_le_bytes(e[0..4].try_into().unwrap());
            let size = i32::from_le_bytes(e[8..12].try_into().unwrap());
            let name = e[16..32]
                .iter()
                .take_while(|&&b| b != 0)
                .map(|&b| b as char)
                .collect::<String>()
                .to_ascii_lowercase();
            lumps.push((name, filepos.max(0) as u32, size.max(0) as u32));
        }
        Ok(Wad {
            data: data.to_vec(),
            lumps,
        })
    }

    /// Raw lump bytes by lowercase name.
    fn lump(&self, name: &str) -> Option<Vec<u8>> {
        let (start, size) = self
            .lumps
            .iter()
            .find(|(n, _, _)| n.eq_ignore_ascii_case(name))
            .map(|&(_, s, z)| (s as usize, z as usize))?;
        Some(self.data.get(start..start.checked_add(size)?)?.to_vec())
    }
}

/// 256 RGB triples.
fn palette(raw: &[u8]) -> Result<[u8; 768], String> {
    if raw.len() < 768 {
        return Err(format!("palette.lmp: {} bytes, need 768", raw.len()));
    }
    let mut pal = [0u8; 768];
    pal.copy_from_slice(&raw[..768]);
    Ok(pal)
}

/// Decode a pic `.lmp`: `i32 w, i32 h, i32 size, i32 offset` + indices.
/// `width*height` is authoritative; the data may be short (clamp).
fn decode_pic(raw: &[u8]) -> Result<Pic, String> {
    if raw.len() < 8 {
        return Err("pic: truncated header".into());
    }
    let w = i32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let h = i32::from_le_bytes(raw[4..8].try_into().unwrap()) as usize;
    if w == 0 || h == 0 {
        return Err("pic: empty".into());
    }
    if w > 64 || h > 64 {
        return Err("HUD picture exceeds atlas cell".into());
    }
    let n = w * h;
    let take = n.min(raw.len() - 8);
    let mut data = raw[8..8 + take].to_vec();
    data.resize(n, TRANSPARENT); // short data: pad transparent
    Ok(Pic { w, h, data })
}

/// Blit a palette-index pic into the RGBA atlas at (x, y); 255 = transparent.
fn blit(rgba: &mut [u8], stride: usize, x: usize, y: usize, pic: &Pic, pal: &[u8; 768]) {
    for row in 0..pic.h {
        for col in 0..pic.w {
            let idx = pic.data[row * pic.w + col] as usize;
            if idx == TRANSPARENT as usize {
                continue;
            }
            let o = ((y + row) * stride + x + col) * 4;
            rgba[o..o + 3].copy_from_slice(&pal[idx * 3..idx * 3 + 3]);
            rgba[o + 3] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn le32(v: i32) -> [u8; 4] {
        v.to_le_bytes()
    }

    fn push_str(v: &mut Vec<u8>, s: &str) {
        let mut b = s.as_bytes().to_vec();
        b.resize(16, 0);
        v.extend_from_slice(&b);
    }

    /// WAD2 with `lumps` (name, payload); conchars omitted unless given.
    fn wad(lumps: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut body = Vec::new();
        let mut dir = Vec::new();
        for (name, data) in lumps {
            let pos = 12 + body.len() as i32;
            body.extend_from_slice(data);
            dir.extend_from_slice(&le32(pos)); // filepos
            dir.extend_from_slice(&le32(data.len() as i32)); // disksize
            dir.extend_from_slice(&le32(data.len() as i32)); // size
            dir.push(0x44); // type
            dir.extend_from_slice(&[0, 0, 0]); // compression + pads
            push_str(&mut dir, name);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"WAD2");
        out.extend_from_slice(&le32(lumps.len() as i32));
        out.extend_from_slice(&le32((12 + body.len()) as i32));
        out.extend_from_slice(&body);
        out.extend_from_slice(&dir);
        out
    }

    fn pic_lmp(w: i32, h: i32, indices: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        v.extend_from_slice(&le32(w));
        v.extend_from_slice(&le32(h));
        v.extend_from_slice(indices);
        v
    }

    fn palette_lmp() -> Vec<u8> {
        // index i -> RGB (i, 255-i, 0)
        let mut p = Vec::with_capacity(768);
        for i in 0..=255u8 {
            p.extend_from_slice(&[i, 255 - i, 0]);
        }
        p
    }

    #[test]
    fn wad_parses_directory() {
        let data = wad(&[("num_0", vec![1, 2, 3]), ("num_1", vec![4])]);
        let w = Wad::parse(&data).unwrap();
        assert_eq!(w.lump("NUM_0").unwrap(), vec![1, 2, 3]); // case-insensitive
        assert_eq!(w.lump("num_1").unwrap(), vec![4]);
        assert!(w.lump("nope").is_none());
    }

    #[test]
    fn wad_rejects_bad_header() {
        let mut d = b"XAD2xxx".to_vec();
        d.resize(16, 0);
        assert!(Wad::parse(&d).is_err());
    }

    #[test]
    fn pic_decode_maps_palette_and_transparent() {
        let pic = decode_pic(&pic_lmp(2, 1, &[0, TRANSPARENT])).unwrap();
        assert_eq!((pic.w, pic.h), (2, 1));
        let pal = palette(&palette_lmp()).unwrap();
        let mut rgba = vec![0u8; 2 * 4];
        blit(&mut rgba, 2, 0, 0, &pic, &pal);
        assert_eq!(&rgba[0..4], &[0, 255, 0, 255]); // index 0
        assert_eq!(&rgba[4..8], &[0, 0, 0, 0]); // 255 -> transparent
    }

    #[test]
    fn pic_decode_clamps_short_data() {
        // w*h = 2 but only 1 payload byte: clamp, pad with transparent.
        let mut raw = pic_lmp(2, 1, &[7]);
        raw.truncate(16 + 1);
        let pic = decode_pic(&raw).unwrap();
        assert_eq!(pic.data, vec![7, TRANSPARENT]);
    }

    #[test]
    fn glyph_grid_math() {
        let a = glyph(b'A');
        assert_eq!((a.x, a.y, a.w, a.h), (8, 32, 8, 8));
        let sp = glyph(b' ');
        assert_eq!((sp.x, sp.y), (0, 16));
        let plus = glyph(b'+');
        assert_eq!((plus.x, plus.y), (88, 16));
    }

    #[test]
    fn digit_placement_grid() {
        assert_eq!(
            digit_rect(0),
            Rect {
                x: 0,
                y: 128,
                w: 24,
                h: 24
            }
        );
        assert_eq!(
            digit_rect(7),
            Rect {
                x: 224,
                y: 128,
                w: 24,
                h: 24
            }
        );
        assert_eq!(
            digit_rect(10),
            Rect {
                x: 64,
                y: 160,
                w: 24,
                h: 24
            }
        );
    }

    #[test]
    fn load_packs_atlas() {
        let mut lumps: Vec<(&str, Vec<u8>)> = vec![("conchars", vec![0u8; 128 * 128])];
        let names = [
            "num_0",
            "num_1",
            "num_2",
            "num_3",
            "num_4",
            "num_5",
            "num_6",
            "num_7",
            "num_8",
            "num_9",
            "num_minus",
        ];
        for n in &names {
            lumps.push((n, pic_lmp(24, 24, &vec![0x40; 24 * 24])));
        }
        lumps.push(("backtile", pic_lmp(64, 64, &vec![0x10; 64 * 64])));

        let a = GfxAssets::load_from(&wad(&lumps), &palette_lmp()).unwrap();
        assert_eq!(a.rgba.len(), ATLAS_SIZE * ATLAS_SIZE * 4);
        assert_eq!(
            a.digits[10],
            Rect {
                x: 64,
                y: 160,
                w: 24,
                h: 24
            }
        );
        let t = a.tile.unwrap();
        // Opaque palette-index pixel: alpha set, colour from palette.
        let o = (t.y * ATLAS_SIZE + t.x) * 4;
        assert_eq!(a.rgba[o + 3], 255);
        assert_eq!(a.rgba[o], 0x10);
        // Digit 3 centre is opaque.
        let d = a.digits[3];
        let o = ((d.y + 12) * ATLAS_SIZE + d.x + 12) * 4;
        assert_eq!(a.rgba[o + 3], 255);
    }
}
