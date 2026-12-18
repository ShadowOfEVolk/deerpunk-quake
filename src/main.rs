//! Launcher: validates the id1 data source, builds the quake-server/quake-client
//! cdylibs, then runs the deerpunk engine against them.

use std::path::PathBuf;
use std::process::{Command, Stdio};

const DEFAULT_MAP: &str = "start";
const SERVER_PKG: &str = "quake-server";
const CLIENT_PKG: &str = "quake-client";
const ENGINE_DIR: &str = "../deerpunk";

struct Launch {
    id1: PathBuf,
    map: String,
    engine_args: Vec<String>,
    release: bool,
}

/// ours: [data-dir], then optional `--` or first `+console` token starts engine args.
/// Pure argument handling; no filesystem validation here (tests run without a gamedir).
fn parse_args(argv: &[String]) -> Result<Launch, String> {
    let mut id1: Option<PathBuf> = None;
    let mut engine_args = Vec::new();
    let mut i = 0;
    while i < argv.len() {
        let arg = &argv[i];
        if arg == "--" {
            engine_args.extend(argv[i + 1..].iter().cloned());
            break;
        } else if arg.starts_with('+') || arg.starts_with('-') {
            engine_args.extend(argv[i..].iter().cloned());
            break;
        } else {
            if id1.is_some() {
                return Err(format!("unexpected argument `{arg}`"));
            }
            // `../id` holding `id1/pak0.pak` selects the nested id1; a directory is used as-is
            let p = std::path::Path::new(arg);
            let nested = p.join("id1");
            id1 = Some(if nested.is_dir() {
                nested
            } else {
                p.to_path_buf()
            });
        }
        i += 1;
    }
    let id1 = id1.unwrap_or_else(|| PathBuf::from("gamedir/id1"));
    let map = engine_args
        .iter()
        .position(|a| a == "+map")
        .and_then(|p| engine_args.get(p + 1).cloned())
        .unwrap_or_else(|| DEFAULT_MAP.to_string());
    // default +map must precede engine args like +wait +shot
    if !engine_args.iter().any(|a| a == "+map") {
        engine_args.splice(..0, ["+map".into(), map.clone()]);
    }
    Ok(Launch {
        id1,
        map,
        engine_args,
        release: !cfg!(debug_assertions),
    })
}

/// The cdylib filename for `pkg` from cargo's JSON output (DLL_SUFFIX match; `executable` is null for libs).
fn cdylib_for(pkg: &str, json_out: &str) -> Result<PathBuf, String> {
    let suffix = std::env::consts::DLL_SUFFIX;
    let target_name = pkg.replace('-', "_");
    for line in json_out.lines() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let kind = v["target"]["kind"].as_array();
        if v["reason"] != "compiler-artifact"
            || !kind.is_some_and(|k| k.iter().any(|x| x == "cdylib"))
            || v["target"]["name"].as_str() != Some(target_name.as_str())
        {
            continue;
        }
        for f in v["filenames"].as_array().unwrap_or(&vec![]) {
            if let Some(p) = f.as_str().filter(|p| p.ends_with(suffix)) {
                return Ok(PathBuf::from(p));
            }
        }
    }
    Err(format!("no cdylib produced for {pkg}"))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let launch = parse_args(&argv)?;
    let id1 = launch
        .id1
        .canonicalize()
        .map_err(|e| format!("{}: {e}", launch.id1.display()))?;
    if !id1.is_dir() {
        return Err(format!("data dir `{}` not found", id1.display()));
    }

    // data validation at the trust boundary: readable id1 dir containing the requested map
    let vfs = quake_common::Vfs::open(&id1)?;
    vfs.read(&format!("maps/{}.bsp", launch.map))
        .map_err(|e| format!("map `{}` missing: {e}", launch.map))?;

    let out = Command::new("cargo")
        .args([
            "build",
            "-p",
            SERVER_PKG,
            "-p",
            CLIENT_PKG,
            "--message-format=json-render-diagnostics",
        ])
        .args(std::iter::once("--release").filter(|_| launch.release))
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        std::process::exit(out.status.code().unwrap_or(1));
    }
    let svlib = cdylib_for(SERVER_PKG, &String::from_utf8_lossy(&out.stdout))?;
    let cllib = cdylib_for(CLIENT_PKG, &String::from_utf8_lossy(&out.stdout))?;

    // engine gamedir is always the project gamedir; QUAKE_ID1 is only the pak data source
    let gamedir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("gamedir");
    let shader_dir = std::path::Path::new(ENGINE_DIR)
        .join("examples/showcase/gamedir/shaders")
        .canonicalize()
        .map_err(|e| e.to_string())?;
    // Windows canonicalize returns a verbatim `\\?\` path, but the engine's
    // file URI resolver expects a regular drive-letter path.
    let shader_dir = shader_dir.to_string_lossy();
    let shader_dir = shader_dir
        .strip_prefix(r"\\?\")
        .unwrap_or(&shader_dir);

    let status = Command::new("cargo")
        .current_dir(ENGINE_DIR)
        .env_remove("RUSTUP_TOOLCHAIN")
        .env("SHADER_DIR", shader_dir)
        .arg("run")
        .args(std::iter::once("--release").filter(|_| launch.release))
        .arg("--")
        .args([
            "--gamedir",
            &gamedir.to_string_lossy(),
            "--svlib",
            &svlib.to_string_lossy(),
            "--cllib",
            &cllib.to_string_lossy(),
        ])
        .args(&launch.engine_args)
        .env("QUAKE_MAP", &launch.map)
        .env("QUAKE_ID1", &id1)
        .status()
        .map_err(|e| e.to_string())?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn defaults() {
        let l = parse_args(&args(&[])).unwrap();
        assert_eq!(l.id1, PathBuf::from("gamedir/id1"));
        assert_eq!(l.map, "start");
        assert_eq!(l.engine_args, vec!["+map", "start"]);
    }

    #[test]
    fn default_map_precedes_engine_args() {
        let l = parse_args(&args(&["--", "+wait", "+shot"])).unwrap();
        assert_eq!(l.map, "start");
        assert_eq!(l.engine_args, vec!["+map", "start", "+wait", "+shot"]);
    }

    #[test]
    fn nested_id1_and_supplied_map() {
        let base = std::env::temp_dir().join(format!("deerpunk-launch-{}", std::process::id()));
        std::fs::create_dir_all(base.join("id/id1")).unwrap();
        let l = parse_args(&args(&[
            &base.join("id").to_string_lossy(),
            "--",
            "+map",
            "e1m1",
        ]))
        .unwrap();
        assert_eq!(l.id1, base.join("id/id1"));
        assert_eq!(l.map, "e1m1");
        assert_eq!(l.engine_args, vec!["+map", "e1m1"]);
    }

    #[test]
    fn direct_path_without_separator() {
        let l = parse_args(&args(&["gamedir/id1", "+map", "dm1"])).unwrap();
        assert_eq!(l.id1, PathBuf::from("gamedir/id1"));
        assert_eq!(l.map, "dm1");
    }

    #[test]
    fn release_follows_profile() {
        assert_eq!(
            parse_args(&args(&[])).unwrap().release,
            !cfg!(debug_assertions)
        );
    }

    #[test]
    fn rejects_duplicate_id() {
        assert!(parse_args(&args(&["id1", "id2"])).is_err());
    }
}
