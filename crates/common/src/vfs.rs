//! Read-only virtual filesystem over a Quake `id1` directory: loose files
//! first, then every `*.pak` in the directory (directory order). Lookups are
//! case-insensitive; paths use forward slashes, e.g. `maps/e1m1.bsp`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

const PAK_MAGIC: &[u8; 4] = b"PACK";
const DIRENT_SIZE: u64 = 64;
const MAX_NAME: usize = 56; // pak names are 56 bytes incl. NUL

pub struct Vfs {
    // lowercased name -> source (pak path + range or loose path). First insert
    // wins, so the highest-numbered pakN beats lower paks, which beat loose.
    index: HashMap<String, Source>,
}

enum Source {
    Loose(PathBuf),
    Pak { pak: PathBuf, offset: u64, len: u32 },
}

impl Vfs {
    /// Opens `path` (the `id1` directory itself, or `$QUAKE_ID1`).
    pub fn open(path: &Path) -> Result<Self, String> {
        let root = path
            .canonicalize()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !root.is_dir() {
            return Err(format!("{}: not a directory", root.display()));
        }
        let mut vfs = Vfs {
            index: HashMap::new(),
        };
        let mut paks: Vec<PathBuf> = fs::read_dir(&root)
            .map_err(|e| format!("{}: {e}", root.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .map(|e| e.eq_ignore_ascii_case("pak"))
                    .unwrap_or(false)
            })
            .collect();
        // Quake priority: highest pakN number wins; index in descending order.
        paks.sort_by(|a, b| {
            Self::pak_num(b)
                .cmp(&Self::pak_num(a))
                .then_with(|| b.cmp(a))
        });
        for pak in &paks {
            vfs.index_pak(pak)?;
        }
        // Loose files rank below every pak; symlinks are skipped entirely.
        vfs.index_loose(&root, String::new())?;
        Ok(vfs)
    }

    fn pak_num(p: &Path) -> u32 {
        let stem = p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        stem.strip_prefix("pak")
            .and_then(|n| n.parse().ok())
            .unwrap_or(0)
    }

    fn index_pak(&mut self, path: &Path) -> Result<(), String> {
        use std::io::{Read as _, Seek, SeekFrom};
        let mut f = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        let mut hdr = [0u8; 12];
        f.read_exact(&mut hdr)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if &hdr[0..4] != PAK_MAGIC {
            return Err(format!("{}: bad pak magic", path.display()));
        }
        let (dir_off, dir_len) = {
            let o = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as u64;
            let l = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as u64;
            // Directory must lie inside the file and be whole entries.
            if l % DIRENT_SIZE != 0 || o.saturating_add(l) > file_len {
                return Err(format!("{}: bad pak directory", path.display()));
            }
            (o, l)
        };
        let mut dir = vec![0u8; dir_len as usize];
        f.seek(SeekFrom::Start(dir_off))
            .and_then(|_| f.read_exact(&mut dir))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let n = (dir.len() / 64) as usize;
        for i in 0..n {
            let e = &dir[i * 64..(i + 1) * 64];
            let name = name_from_bytes(&e[0..56]);
            let offset = u32::from_le_bytes(e[56..60].try_into().unwrap()) as u64;
            let size = u32::from_le_bytes(e[60..64].try_into().unwrap()) as u64;
            // Reject (not skip) entries pointing outside the pak (trust boundary).
            if size > file_len || offset.saturating_add(size) > file_len {
                return Err(format!("{}: entry {:?} out of range", path.display(), name));
            }
            self.index
                .entry(name.to_ascii_lowercase())
                .or_insert(Source::Pak {
                    pak: path.to_path_buf(),
                    offset,
                    len: size as u32,
                });
        }
        Ok(())
    }

    fn index_loose(&mut self, dir: &Path, prefix: String) -> Result<(), String> {
        for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
            // file_type() never follows symlinks: no traversal, no loops.
            let ft = entry
                .file_type()
                .map_err(|e| format!("{}: {e}", dir.display()))?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}/{name}")
            };
            if ft.is_dir() {
                self.index_loose(&entry.path(), rel)?;
            } else if ft.is_file() {
                self.index
                    .entry(rel.to_ascii_lowercase())
                    .or_insert(Source::Loose(entry.path()));
            }
        }
        Ok(())
    }

    /// Reads a file by name (forward slashes, case-insensitive).
    pub fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let name = name.trim_start_matches('/');
        let key = name.to_ascii_lowercase();
        let src = self
            .index
            .get(&key)
            .ok_or_else(|| format!("{name}: not found"))?;
        match src {
            Source::Loose(path) => fs::read(path).map_err(|e| format!("{name}: {e}")),
            Source::Pak { pak, offset, len } => {
                let mut buf = vec![0u8; *len as usize];
                let mut f = fs::File::open(pak).map_err(|e| format!("{name}: {e}"))?;
                use std::io::{Read as _, Seek, SeekFrom};
                f.seek(SeekFrom::Start(*offset))
                    .and_then(|_| f.read_exact(&mut buf))
                    .map_err(|e| format!("{name}: {e}"))?;
                Ok(buf)
            }
        }
    }
}

fn name_from_bytes(b: &[u8]) -> String {
    let end = b
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(b.len())
        .min(MAX_NAME);
    String::from_utf8_lossy(&b[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    fn pak_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut data = Vec::new();
        let mut dir = Vec::new();
        for (name, bytes) in entries {
            let mut nb = name.as_bytes().to_vec();
            nb.resize(56, 0);
            dir.extend_from_slice(&nb);
            dir.extend_from_slice(&((128 + data.len()) as u32).to_le_bytes());
            dir.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            data.extend_from_slice(bytes);
        }
        let mut out = b"PACK".to_vec();
        out.extend_from_slice(&((128 + data.len()) as u32).to_le_bytes());
        out.extend_from_slice(&(dir.len() as u32).to_le_bytes());
        out.resize(128, 0);
        out.extend_from_slice(&data);
        out.extend_from_slice(&dir);
        out
    }

    fn write(path: &Path, bytes: &[u8]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::File::create(path).unwrap().write_all(bytes).unwrap();
    }

    #[test]
    fn pak_beats_pak_beats_loose_case_insensitive() {
        let dir = std::env::temp_dir().join(format!("dqvfs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        write(
            &dir.join("pak0.pak"),
            &pak_bytes(&[("maps/e1m1.bsp", b"pak0")]),
        );
        write(
            &dir.join("pak1.pak"),
            &pak_bytes(&[("maps/e1m1.bsp", b"pak1")]),
        );
        write(&dir.join("Maps").join("E1M1.BSP"), b"loose");
        let vfs = Vfs::open(&dir).unwrap();
        assert_eq!(vfs.read("maps/E1M1.bsp").unwrap(), b"pak1");
        write(
            &dir.join("pak11.pak"),
            &pak_bytes(&[("maps/e1m1.bsp", b"pak11")]),
        );
        drop(vfs);
        let vfs = Vfs::open(&dir).unwrap();
        assert_eq!(vfs.read("maps/e1m1.BSP").unwrap(), b"pak11");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn loose_only_when_absent_from_paks() {
        let dir = std::env::temp_dir().join(format!("dqvfs4-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        write(
            &dir.join("pak0.pak"),
            &pak_bytes(&[("maps/e1m1.bsp", b"pak0")]),
        );
        write(&dir.join("maps").join("joe.bsp"), b"loose");
        let vfs = Vfs::open(&dir).unwrap();
        assert_eq!(vfs.read("maps/e1m1.bsp").unwrap(), b"pak0");
        assert_eq!(vfs.read("maps/joe.bsp").unwrap(), b"loose");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pak_read_and_malformed_paks_rejected() {
        let dir = std::env::temp_dir().join(format!("dqvfs2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut bytes = pak_bytes(&[("progs/ogre.mdl", b"OGREDATA")]);
        write(&dir.join("pak0.pak"), &bytes);
        let vfs = Vfs::open(&dir).unwrap();
        assert_eq!(vfs.read("progs/ogre.mdl").unwrap(), b"OGREDATA");
        assert!(vfs.read("missing.txt").is_err());
        drop(vfs);
        let _ = fs::remove_dir_all(&dir);
        // bad pak: truncated directory range -> whole pak rejected
        bytes[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        write(&dir.join("pak0.pak"), &bytes);
        assert!(Vfs::open(&dir).is_err());
        // entry offset past EOF -> open rejects instead of skipping
        let mut bad = pak_bytes(&[("progs/ogre.mdl", b"OGREDATA")]);
        let dir_start = bad.len() - 64;
        bad[dir_start + 56..dir_start + 60].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        write(&dir.join("pak0.pak"), &bad);
        assert!(Vfs::open(&dir).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn highest_numeric_pak_wins() {
        let dir = std::env::temp_dir().join(format!("dqvfs3-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        write(
            &dir.join("pak11.pak"),
            &pak_bytes(&[("sound/amb.wav", b"first")]),
        );
        write(
            &dir.join("pak2.pak"),
            &pak_bytes(&[("sound/amb.wav", b"second")]),
        );
        let vfs = Vfs::open(&dir).unwrap();
        assert_eq!(vfs.read("sound/amb.wav").unwrap(), b"first");
        let _ = fs::remove_dir_all(&dir);
    }
}
