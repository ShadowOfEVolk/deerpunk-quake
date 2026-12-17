//! Quake `gfx/palette.lmp` loading. The file is 768 bytes = 256 RGB triples,
//! straight byte values (row 0 = the model/sprites' shared colour table).
//! `alpha` is always 255 — Quake palettes are opaque; sprites decide their
//! own transparency from the stored palette index.

use std::rc::Rc;

use quake_common::Vfs;

/// Palette rows in the real `id1` dir.
pub const PALETTE_NAME: &str = "gfx/palette.lmp";
pub const PALETTE_SIZE: usize = 256;
pub const RGB_BYTES: usize = PALETTE_SIZE * 3;

/// `[r,g,b,a, r,g,b,a, …]` for all 256 colours (1024 bytes).
///
/// Past the 256 entries the slice has `PALETTE_SIZE * 4` bytes (alpha 255),
/// so callers can index it like a packed colour array.
pub fn palette_rgba(lmp: &[u8]) -> Vec<u8> {
    let mut rgba = vec![0u8; PALETTE_SIZE * 4];
    let have = lmp.len() / 3;
    for i in 0..PALETTE_SIZE {
        // Tolerate a short/partial lmp (tests): unresolved entries stay black.
        if i < have {
            rgba[i * 4..i * 4 + 3].copy_from_slice(&lmp[i * 3..i * 3 + 3]);
        }
        rgba[i * 4 + 3] = 255;
    }
    rgba
}

/// Read and validate the palette. `None` means the id1 dir has no (usable)
/// `gfx/palette.lmp` — callers skip model/sprite rendering on `None` rather
/// than render with a wrong colour table.
pub fn load(vfs: &Vfs) -> Result<Rc<[u8; PALETTE_SIZE * 4]>, String> {
    let raw = vfs.read(PALETTE_NAME)?;
    if raw.len() != RGB_BYTES {
        return Err(format!(
            "{PALETTE_NAME}: expected {RGB_BYTES} bytes, got {}",
            raw.len()
        ));
    }
    let rgba = palette_rgba(&raw);
    let arr: [u8; PALETTE_SIZE * 4] = rgba
        .try_into()
        .map_err(|_| "palette resize impossible".to_string())?;
    Ok(Rc::new(arr))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_index0_transparent() {
        let mut lmp = vec![0u8; RGB_BYTES];
        lmp[0] = 10;
        lmp[1] = 20;
        lmp[2] = 30;
        let rgba = palette_rgba(&lmp);
        assert_eq!(&rgba[0..4], &[10, 20, 30, 255]);
        assert_eq!(rgba.len(), PALETTE_SIZE * 4);
        // Colour 255 alpha is opaque too.
        assert_eq!(rgba[PALETTE_SIZE * 4 - 1], 255);
    }
}
