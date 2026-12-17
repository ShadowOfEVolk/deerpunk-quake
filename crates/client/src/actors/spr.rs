//! Real Quake sprite (`.spr`, IDSP) parser.
//!
//! Shareware `id1` sprites are version 1 with a 36-byte header whose `type`
//! field is the camera-align kind; the **frame grouping is tagged per frame**
//! (leading `int type`: 0 = single, 1 = group). Each frame member is
//! `originx, originy, width, height` followed by `width*height` palette
//! indices. Palette index 0 is the sprite's transparent colour.

/// `IDSP` little-endian.
const IDSP: i32 = 0x5053_4449;

/// One top-level sprite frame: a single member, or a group cycling in time.
#[derive(Clone, Debug)]
pub struct Frame {
    /// Frame members (`(rgba, width, height, originx, originy)`).
    pub members: Vec<Member>,
    /// Seconds per member for group frames (0 for single).
    pub interval: f32,
}

#[derive(Clone, Debug)]
pub struct Member {
    pub width: u32,
    pub height: u32,
    pub origin_x: i32,
    pub origin_y: i32,
    /// `width*height*4` RGBA (palette index 0 = transparent alpha).
    pub rgba: Vec<u8>,
}

/// Parsed `.spr`.
pub struct Spr {
    pub name: String,
    /// Camera-align kind from the header (`type`): 0..4 (upright billboard,
    /// face-up, plain billboard, oriented, …). We honour the common upright-
    /// billboard kind; others render as a generic camera billboard too.
    pub kind: u32,
    pub frames: Vec<Frame>,
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }
    fn i32(&mut self) -> Result<i32, String> {
        if self.p + 4 > self.b.len() {
            return Err("spr: overrun".into());
        }
        let v = i32::from_le_bytes(self.b[self.p..self.p + 4].try_into().unwrap());
        self.p += 4;
        Ok(v)
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.p + n > self.b.len() {
            return Err("spr: overrun".into());
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn f32(&mut self) -> Result<f32, String> {
        if self.p + 4 > self.b.len() {
            return Err("spr: overrun".into());
        }
        let v = f32::from_le_bytes(self.b[self.p..self.p + 4].try_into().unwrap());
        self.p += 4;
        Ok(v)
    }
}

pub fn parse(buf: &[u8], name: &str, palette: &[u8]) -> Result<Spr, String> {
    let mut r = Reader::new(buf);
    if r.i32()? != IDSP {
        return Err(format!("{name}: not an IDSP sprite"));
    }
    let version = r.i32()?;
    if version != 1 && version != 2 {
        return Err(format!("{name}: unsupported sprite version {version}"));
    }
    let kind = r.i32()? as u32;
    let _br = r.f32()?;
    let _b0 = r.i32()?;
    let _b1 = r.i32()?;
    let numframes = r.i32()?;
    let _beam = r.f32()?;
    let _sync = r.i32()?;

    let mut frames = Vec::with_capacity(numframes as usize);
    for _ in 0..numframes {
        let t = r.i32()?;
        if t == 0 {
            let members = vec![read_member(&mut r, palette)?];
            frames.push(Frame {
                members,
                interval: 0.0,
            });
        } else if t == 1 {
            let nf = r.i32()?;
            if nf <= 0 || nf > 64 {
                return Err(format!("{name}: bad sprite group size {nf}"));
            }
            let mut intervals = Vec::with_capacity(nf as usize);
            for _ in 0..nf {
                intervals.push(r.f32()?);
            }
            let mut members = Vec::with_capacity(nf as usize);
            for _ in 0..nf {
                members.push(read_member(&mut r, palette)?);
            }
            frames.push(Frame {
                members,
                interval: intervals[0],
            });
        } else {
            return Err(format!("{name}: bad sprite frame type {t}"));
        }
    }
    // Degenerate guard.
    let total_px: usize = frames
        .iter()
        .map(|f| {
            f.members
                .iter()
                .map(|m| (m.width * m.height) as usize)
                .sum::<usize>()
        })
        .sum();
    if total_px > 128 * 1024 * 1024 {
        return Err(format!("{name}: sprite too large ({total_px} px)"));
    }

    Ok(Spr {
        name: name.to_string(),
        kind,
        frames,
    })
}

fn read_member(r: &mut Reader, palette: &[u8]) -> Result<Member, String> {
    let origin_x = r.i32()?;
    let origin_y = r.i32()?;
    let width = r.i32()?;
    let height = r.i32()?;
    if width <= 0 || height <= 0 || (width as u64 * height as u64) > 4 * 1024 * 1024 {
        return Err(format!("spr: bad member size {width}x{height}"));
    }
    let n = (width as usize) * (height as usize);
    let data = r.bytes(n)?;
    let mut rgba = vec![0u8; n * 4];
    for (i, &idx) in data.iter().enumerate() {
        let o = (idx as usize) * 4;
        rgba[i * 4..i * 4 + 3].copy_from_slice(&palette[o..o + 3]);
        // Sprite transparency: palette index 0 is fully transparent.
        rgba[i * 4 + 3] = if idx == 0 { 0 } else { 255 };
    }
    Ok(Member {
        width: width as u32,
        height: height as u32,
        origin_x,
        origin_y,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use crate::actors::palette::palette_rgba;

    #[test]
    fn parse_single_frame() {
        let pal = palette_rgba(&[7u8, 8, 9]);
        let bytes = build();
        let spr = super::parse(&bytes, "x.spr", &pal).unwrap();
        assert_eq!(spr.frames.len(), 1);
        assert_eq!(spr.frames[0].members.len(), 1);
        // Pixel palette index 5 stays opaque; index 0 would be transparent.
    }

    fn build() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&0x5053_4449u32.to_le_bytes());
        b.extend_from_slice(&1i32.to_le_bytes());
        b.extend_from_slice(&0i32.to_le_bytes()); // type
        b.extend_from_slice(&0f32.to_le_bytes()); // br
        b.extend_from_slice(&0i32.to_le_bytes()); // b0
        b.extend_from_slice(&0i32.to_le_bytes()); // b1
        b.extend_from_slice(&1i32.to_le_bytes()); // numframes
        b.extend_from_slice(&0f32.to_le_bytes()); // beam
        b.extend_from_slice(&0i32.to_le_bytes()); // sync
        b.extend_from_slice(&0i32.to_le_bytes()); // frame type single
        b.extend_from_slice(&0i32.to_le_bytes()); // originx
        b.extend_from_slice(&0i32.to_le_bytes()); // originy
        b.extend_from_slice(&1i32.to_le_bytes()); // width
        b.extend_from_slice(&1i32.to_le_bytes()); // height
        b.push(5); // pixel palette index
        b
    }
}
